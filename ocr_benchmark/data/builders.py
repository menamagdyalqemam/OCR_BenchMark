"""Builders: turn one downloaded source into the standard layout (see ``store``).

Each builder has the signature ``build(spec, ctx, writer) -> dict`` and returns extra
fields to record in the dataset's info.json.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image
from tqdm import tqdm

from .registry import DatasetSpec
from .store import DatasetWriter

log = logging.getLogger(__name__)


@dataclass
class BuildContext:
    raw_dir: Path  # staging directory for this source repo (shared by specs on the same repo)
    revision: str  # resolved commit sha of the source repo


# ------------------------------------------------------------------ generic HF parquet


def _image_column(schema) -> str:
    for f in schema:
        if f.name == "image":
            return f.name
    for f in schema:  # any {bytes, path} struct column
        t = f.type
        if getattr(t, "num_fields", 0) and {t.field(i).name for i in range(t.num_fields)} >= {"bytes", "path"}:
            return f.name
    raise RuntimeError(f"No image column in parquet schema: {schema.names}")


def build_hf_parquet(spec: DatasetSpec, ctx: BuildContext, writer: DatasetWriter) -> dict:
    """Datasets pushed with `datasets.push_to_hub`: an image column plus ground-truth columns."""
    snapshot_download(
        spec.repo_id,
        repo_type="dataset",
        revision=ctx.revision,
        allow_patterns=[spec.parquet_glob],
        local_dir=ctx.raw_dir,
    )
    files = sorted(ctx.raw_dir.glob(spec.parquet_glob))
    if not files:
        raise RuntimeError(f"No files matching {spec.parquet_glob!r} in {spec.repo_id}@{ctx.revision}")

    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    formats: Counter = Counter()
    missing_gt = 0
    idx = 0
    with tqdm(total=total, desc=spec.name, unit="img") as bar:
        for f in files:
            pf = pq.ParquetFile(f)
            image_col = _image_column(pf.schema_arrow)
            for batch in pf.iter_batches(batch_size=16):
                for row in batch.to_pylist():
                    image = row.pop(image_col) or {}
                    if spec.text_fn is not None:
                        text, gt_format = spec.text_fn(row)
                    elif spec.text_field is not None:
                        text, gt_format = row.pop(spec.text_field), spec.gt_format
                    else:
                        text, gt_format = None, spec.gt_format
                    if spec.gt_format != "layout" and not text:
                        missing_gt += 1
                    meta = dict(row)
                    if image.get("path"):
                        meta["source_image_path"] = image["path"]
                    preferred = row.get(spec.id_field) if spec.id_field else None
                    writer.add(
                        preferred if preferred not in (None, "") else f"{idx:05d}",
                        image.get("bytes"),
                        text=text,
                        gt_format=gt_format,
                        meta=meta,
                    )
                    formats[gt_format] += 1
                    idx += 1
                    bar.update()
    if missing_gt:
        log.warning("%s: %d samples have empty ground truth", spec.name, missing_gt)
    extra = {"source_files": [f.relative_to(ctx.raw_dir).as_posix() for f in files]}
    if len(formats) > 1:
        extra["gt_format_counts"] = dict(formats)
    if missing_gt:
        extra["samples_without_gt"] = missing_gt
    return extra


# ------------------------------------------------------------------------- MDPBench (ar)

MDP_ANNOTATION = "MDPBench_public.json"
MDP_IMAGE_DIR = "MDPBench_img_public"
MDP_LANG_PREFIX = "ar_"
MDP_LANG_NAME = "Arabic"
MDP_OUT_ANNOTATION = "MDPBench_public_ar.json"
_MDP_NAME = re.compile(r"^(?P<lang>[A-Za-z-]+)_(?P<doc_type>[a-z]+)_(?P<num>\d+)(?:_(?P<cond>.+))?$")
_MDP_SKIP = {"figure", "abandon", "text_mask", "table_mask", "need_mask"}


def omnidoc_page_to_markdown(page: dict) -> str:
    """Flatten an OmniDocBench-format page annotation into reading-order Markdown.

    Blocks without a reading order (MDPBench gives headers and footers none) and
    blocks without text (figures, masks) are left out. Titles become ``#`` headings,
    tables use their HTML and display equations their LaTeX. Blocks linked by a
    ``truncated`` relation (a paragraph continued in the next column) are joined
    with a space. This is a convenience target; MDPBench's official scorer reads the
    structured JSON written alongside the manifest.
    """
    blocks = [
        b for b in page.get("layout_dets", [])
        if b.get("order") is not None and b.get("category_type") not in _MDP_SKIP
    ]
    blocks.sort(key=lambda b: b["order"])
    truncated = {
        (r.get("source_anno_id"), r.get("target_anno_id"))
        for r in (page.get("extra") or {}).get("relation", [])
        if r.get("relation_type") == "truncated"
    }
    parts: list[str] = []
    prev_id = None
    for b in blocks:
        cat = b.get("category_type")
        if cat == "table":
            content = b.get("html") or b.get("latex") or b.get("text")
        elif cat == "equation_isolated":
            latex = (b.get("latex") or b.get("text") or "").strip()
            content = f"$$\n{latex}\n$$" if latex else None
        else:
            content = b.get("text")
        if not content or not content.strip():
            continue
        content = content.strip()
        if cat == "title":
            content = f"# {content}"
        if parts and (prev_id, b.get("anno_id")) in truncated:
            parts[-1] = f"{parts[-1]} {content}"
        else:
            parts.append(content)
        prev_id = b.get("anno_id")
    return "\n\n".join(parts)


def build_mdpbench(spec: DatasetSpec, ctx: BuildContext, writer: DatasetWriter) -> dict:
    """The Arabic pages of MDPBench's public set, with images kept under their original
    names so predictions named ``<image stem>.md`` work with the official scorer."""
    snapshot_download(
        spec.repo_id,
        repo_type="dataset",
        revision=ctx.revision,
        allow_patterns=[MDP_ANNOTATION, f"{MDP_IMAGE_DIR}/{MDP_LANG_PREFIX}*"],
        local_dir=ctx.raw_dir,
    )
    with open(ctx.raw_dir / MDP_ANNOTATION, encoding="utf-8") as f:
        pages = json.load(f)
    pages = [p for p in pages if p["page_info"]["image_path"].startswith(MDP_LANG_PREFIX)]
    if not pages:
        raise RuntimeError(f"No {MDP_LANG_NAME} pages found in {MDP_ANNOTATION}")

    captures: Counter = Counter()
    docs: set[str] = set()
    for page in tqdm(pages, desc=spec.name, unit="img"):
        info = page["page_info"]
        filename = info["image_path"]
        language = (info.get("page_attribute") or {}).get("language")
        if language != MDP_LANG_NAME:
            raise RuntimeError(f"{filename}: language is {language!r}, expected {MDP_LANG_NAME!r}")
        src = ctx.raw_dir / MDP_IMAGE_DIR / filename
        if not src.is_file():
            raise FileNotFoundError(f"Annotated image missing from the download: {src}")
        stem, suffix = Path(filename).stem, Path(filename).suffix
        m = _MDP_NAME.match(stem)
        if not m:
            raise RuntimeError(f"Unexpected MDPBench file name: {filename}")
        doc_id = f"{m['lang']}_{m['doc_type']}_{m['num']}"
        capture = "photographed" if m["cond"] else "digital"
        captures[capture] += 1
        docs.add(doc_id)
        sample_id = writer.add(
            stem,
            src.read_bytes(),
            text=omnidoc_page_to_markdown(page),
            gt_format="markdown",
            ext=suffix,
            meta={
                "language": language,
                "doc_id": doc_id,
                "doc_type": m["doc_type"],
                "capture": capture,
                "conditions": m["cond"].split("_") if m["cond"] else [],
                "source_image": filename,
                "num_blocks": len(page.get("layout_dets", [])),
            },
        )
        if sample_id != stem:
            raise RuntimeError(f"Image name {filename} collided with another sample")

    with open(writer.dir / MDP_OUT_ANNOTATION, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False)
    return {
        "annotation_file": MDP_OUT_ANNOTATION,
        "num_documents": len(docs),
        "captures": dict(captures),
        "note": (
            "MDPBench has 3,400 images in 17 languages: 2,720 public, 680 private (unreleased). "
            "This is every Arabic page of the public set. `text` is reading-order Markdown "
            "derived from the annotation; the official scorer uses annotation_file."
        ),
    }


# ------------------------------------------------------------------------------ KHATT

KHATT_IMAGES_TAR = "khatt-paragraphs-images.tar.gz"
KHATT_TEXT_TAR = "khatt-paragraphs-text.tar.gz"
KHATT_LINE_REPO = "johnlockejrr/KHATT_v1.0_dataset"
_KHATT_STEM = re.compile(r"^(?P<form>AHTD\w+?)_Para(?P<para>\d+)$")
_KHATT_LINE_FILE = re.compile(r"^data/(?P<split>train|validation|test)/(?P<form>AHTD\w+?)_Para\d+_\d+\.\w+$")
_KHATT_FIXED_PARAS = {1, 4}  # Para1 and Para4 carry KHATT's fixed text; Para2/3 are unique
PAGE_MARGIN = 60
PAGE_GAP = 60


def clean_khatt_text(raw: str) -> str:
    """Drop the transcribers' ``#`` markers and normalise spaces; keep the line breaks."""
    lines = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = re.sub(r"[ \t ]+", " ", line.replace("#", " ")).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _decode_khatt(data: bytes, name: str) -> str:
    for enc in ("cp1256", "utf-8"):  # the source loader reads these files as windows-1256
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    log.warning("KHATT %s: undecodable bytes replaced", name)
    return data.decode("cp1256", errors="replace")


def _safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    if hasattr(tarfile, "data_filter"):
        tar.extractall(dest, filter="data")
        return
    root = dest.resolve()
    members = []
    for m in tar.getmembers():
        target = (dest / m.name).resolve()
        if not (m.isfile() or m.isdir()) or root not in (target, *target.parents):
            raise RuntimeError(f"Refusing to extract unsafe archive member: {m.name}")
        members.append(m)
    tar.extractall(dest, members=members)


@dataclass
class _KhattSource:
    images: dict[str, Path]  # "AHTD3A0001_Para1" -> image file
    texts: dict[str, str]  # same key -> raw transcription
    line_splits: dict[str, str]  # form id -> split in the KHATT v1.0 line-level release
    line_split_revision: Optional[str]


def _khatt_line_splits() -> tuple[dict[str, str], Optional[str]]:
    """Best effort: which official split (train/validation/test) each form's lines are in,
    read from the file names of the KHATT v1.0 line-level mirror. Lets you keep forms a
    model was trained on out of an evaluation."""
    try:
        api = HfApi()
        sha = api.dataset_info(KHATT_LINE_REPO).sha
        files = api.list_repo_files(KHATT_LINE_REPO, repo_type="dataset", revision=sha)
    except Exception as e:  # network or Hub errors must not block the build
        log.warning("Could not read KHATT line splits from %s (%s); khatt_line_split will be null", KHATT_LINE_REPO, e)
        return {}, None
    splits: dict[str, str] = {}
    for f in files:
        m = _KHATT_LINE_FILE.match(f)
        if m:
            splits.setdefault(m["form"], m["split"])
    return splits, sha


_KHATT_CACHE: dict[Path, _KhattSource] = {}  # khatt_paragraphs and khatt_pages share one source


def _prepare_khatt(spec: DatasetSpec, ctx: BuildContext) -> _KhattSource:
    extracted = ctx.raw_dir / "extracted"
    marker = extracted / ".complete"
    cached = _KHATT_CACHE.get(ctx.raw_dir)
    if cached is not None and marker.exists():
        return cached

    for fname in (KHATT_IMAGES_TAR, KHATT_TEXT_TAR):
        hf_hub_download(spec.repo_id, fname, repo_type="dataset", revision=ctx.revision, local_dir=ctx.raw_dir)
    if not marker.exists():
        shutil.rmtree(extracted, ignore_errors=True)
        extracted.mkdir(parents=True)
        log.info("Extracting %s", KHATT_IMAGES_TAR)
        with tarfile.open(ctx.raw_dir / KHATT_IMAGES_TAR) as tar:
            _safe_extract(tar, extracted)
        marker.touch()
    images = {p.stem: p for p in extracted.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}}

    texts: dict[str, str] = {}
    with tarfile.open(ctx.raw_dir / KHATT_TEXT_TAR) as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.endswith(".txt"):
                stem = Path(m.name).stem
                texts[stem] = _decode_khatt(tar.extractfile(m).read(), stem)

    if not images or not texts:
        raise RuntimeError(f"KHATT archives yielded {len(images)} images and {len(texts)} transcriptions")
    splits, split_sha = _khatt_line_splits()
    _KHATT_CACHE[ctx.raw_dir] = _KhattSource(images, texts, splits, split_sha)
    return _KHATT_CACHE[ctx.raw_dir]


def _khatt_provenance(src: _KhattSource) -> dict:
    return {
        "khatt_line_split_source": f"{KHATT_LINE_REPO}@{src.line_split_revision}" if src.line_split_revision else None,
        "forms_with_line_split": len({k.split("_Para")[0] for k in src.images} & set(src.line_splits)),
    }


def build_khatt_paragraphs(spec: DatasetSpec, ctx: BuildContext, writer: DatasetWriter) -> dict:
    src = _prepare_khatt(spec, ctx)
    kinds: Counter = Counter()
    skipped = 0
    for stem in tqdm(sorted(src.images), desc=spec.name, unit="img"):
        m = _KHATT_STEM.match(stem)
        if not m or stem not in src.texts:
            skipped += 1
            continue
        para = int(m["para"])
        kind = "fixed" if para in _KHATT_FIXED_PARAS else "unique"
        kinds[kind] += 1
        path = src.images[stem]
        writer.add(
            stem,
            path.read_bytes(),
            text=clean_khatt_text(src.texts[stem]),
            gt_format="text",
            ext=path.suffix.lower(),
            meta={
                "form_id": m["form"],
                "paragraph": para,
                "text_type": kind,
                "khatt_line_split": src.line_splits.get(m["form"]),
                "text_raw": src.texts[stem],
            },
        )
    if skipped:
        log.warning("%s: skipped %d images without a matching transcription", spec.name, skipped)
    return {"text_types": dict(kinds), "skipped": skipped, **_khatt_provenance(src)}


def _compose_page(paths: list[Path]) -> tuple[bytes, list[list[int]]]:
    """Stack paragraph images top to bottom, right-aligned (Arabic is right-to-left),
    on a white page. Returns JPEG bytes and each paragraph's [x0, y0, x1, y1] box.
    The KHATT scans are grayscale (R=G=B), so the page is saved single-channel."""
    ims = []
    for p in paths:
        with Image.open(p) as im:
            ims.append(im.convert("L"))
    width = max(im.width for im in ims) + 2 * PAGE_MARGIN
    height = sum(im.height for im in ims) + PAGE_GAP * (len(ims) - 1) + 2 * PAGE_MARGIN
    page = Image.new("L", (width, height), 255)
    boxes, y = [], PAGE_MARGIN
    for im in ims:
        x = width - PAGE_MARGIN - im.width
        page.paste(im, (x, y))
        boxes.append([x, y, x + im.width, y + im.height])
        y += im.height + PAGE_GAP
    buf = BytesIO()
    page.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), boxes


def build_khatt_pages(spec: DatasetSpec, ctx: BuildContext, writer: DatasetWriter) -> dict:
    """One page per KHATT form: its four paragraph images in order, with the four
    transcriptions joined by blank lines. Real form scans are not publicly mirrored."""
    src = _prepare_khatt(spec, ctx)
    forms: dict[str, dict[int, str]] = defaultdict(dict)
    for stem in src.images:
        m = _KHATT_STEM.match(stem)
        if m and stem in src.texts:
            forms[m["form"]][int(m["para"])] = stem
    incomplete = 0
    for form in tqdm(sorted(forms), desc=spec.name, unit="page"):
        paras = forms[form]
        if sorted(paras) != [1, 2, 3, 4]:
            incomplete += 1
            continue
        stems = [paras[i] for i in (1, 2, 3, 4)]
        image, boxes = _compose_page([src.images[s] for s in stems])
        writer.add(
            form,
            image,
            text="\n\n".join(clean_khatt_text(src.texts[s]) for s in stems),
            gt_format="text",
            meta={
                "form_id": form,
                "composite": True,
                "paragraphs": stems,
                "paragraph_boxes": boxes,
                "khatt_line_split": src.line_splits.get(form),
            },
        )
    if incomplete:
        log.warning("%s: skipped %d forms without all four paragraphs", spec.name, incomplete)
    return {
        "composite": True,
        "layout": f"Para1-4 top to bottom, right-aligned, {PAGE_MARGIN}px margin, {PAGE_GAP}px gap, grayscale JPEG q95",
        "skipped_incomplete_forms": incomplete,
        **_khatt_provenance(src),
    }


BUILDERS: dict[str, Callable[[DatasetSpec, BuildContext, DatasetWriter], dict]] = {
    "hf_parquet": build_hf_parquet,
    "mdpbench": build_mdpbench,
    "khatt_paragraphs": build_khatt_paragraphs,
    "khatt_pages": build_khatt_pages,
}
