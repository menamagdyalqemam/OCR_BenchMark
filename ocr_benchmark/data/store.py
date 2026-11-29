"""On-disk layout of a built dataset, plus the writer and reader for it.

Every dataset, whatever its source format, is stored the same way::

    <root>/<name>/
        info.json        provenance and counts; written last, so it marks a complete build
        manifest.jsonl   one JSON record per sample (see ``Sample``)
        images/          the image files, byte-for-byte as published by the source
        ...              builder-specific extras (e.g. MDPBench_public_ar.json)

A manifest record looks like::

    {"id": "...", "image": "images/<id>.png", "width": 1024, "height": 768,
     "text": "<ground truth or null>", "gt_format": "text", "meta": {...}}

``text`` holds the ground truth in the format named by ``gt_format`` (text,
markdown, html, csv, json) and is ``null`` for layout-only datasets, whose
annotations live in ``meta``. ``meta`` keeps every other source field verbatim.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Union

from PIL import Image

FORMAT_VERSION = 1
INFO_FILE = "info.json"
MANIFEST_FILE = "manifest.jsonl"
IMAGES_DIR = "images"

_EXT_BY_PIL_FORMAT = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "TIFF": ".tif",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
}

PathLike = Union[str, "os.PathLike[str]"]


def default_root() -> Path:
    """Data root: $OCR_BENCH_DATA if set, else ``<repo>/data``."""
    env = os.environ.get("OCR_BENCH_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def _resolve_root(root: Optional[PathLike]) -> Path:
    return Path(root) if root is not None else default_root()


def safe_id(value: Any) -> str:
    """Make ``value`` safe to use as a file name on every OS."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return s or "sample"


def _image_size_and_ext(data: bytes) -> tuple[int, int, str]:
    with Image.open(io.BytesIO(data)) as im:
        width, height = im.size
        ext = _EXT_BY_PIL_FORMAT.get(im.format or "", ".img")
    return width, height, ext


class DatasetWriter:
    """Builds a dataset in ``<root>/<name>.partial`` and moves it into place on commit.

    A crash or error leaves the previous build (if any) untouched.
    """

    def __init__(self, root: Path, name: str):
        self.name = name
        self.final_dir = root / name
        self.dir = root / f"{name}.partial"
        if self.dir.exists():
            shutil.rmtree(self.dir)
        (self.dir / IMAGES_DIR).mkdir(parents=True)
        self._manifest = open(self.dir / MANIFEST_FILE, "w", encoding="utf-8", newline="\n")
        self._ids: set[str] = set()
        self.count = 0

    def __enter__(self) -> "DatasetWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()

    def _unique_id(self, preferred: Any) -> str:
        base = safe_id(preferred)
        sample_id, n = base, 1
        while sample_id in self._ids:
            sample_id = f"{base}_{n}"
            n += 1
        self._ids.add(sample_id)
        return sample_id

    def add(
        self,
        preferred_id: Any,
        image: bytes,
        *,
        text: Optional[str],
        gt_format: str,
        meta: Optional[dict] = None,
        ext: Optional[str] = None,
    ) -> str:
        """Store one sample. ``image`` is written unchanged; returns the final id."""
        if not image:
            raise ValueError(f"{self.name}: sample {preferred_id!r} has no image bytes")
        width, height, detected_ext = _image_size_and_ext(image)
        sample_id = self._unique_id(preferred_id)
        rel = f"{IMAGES_DIR}/{sample_id}{ext or detected_ext}"
        (self.dir / rel).write_bytes(image)
        record = {
            "id": sample_id,
            "image": rel,
            "width": width,
            "height": height,
            "text": text,
            "gt_format": gt_format,
            "meta": meta or {},
        }
        self._manifest.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self.count += 1
        return sample_id

    def commit(self, info: dict) -> Path:
        self._manifest.close()
        if self.count == 0:
            raise RuntimeError(f"{self.name}: no samples were written")
        info = {
            **info,
            "num_samples": self.count,
            "format_version": FORMAT_VERSION,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with open(self.dir / INFO_FILE, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        if self.final_dir.exists():
            shutil.rmtree(self.final_dir)
        self.dir.rename(self.final_dir)
        return self.final_dir

    def abort(self) -> None:
        if not self._manifest.closed:
            self._manifest.close()
        shutil.rmtree(self.dir, ignore_errors=True)


# --------------------------------------------------------------------------- reading


@dataclass
class Sample:
    dataset: str
    id: str
    image_path: Path
    text: Optional[str]
    gt_format: str
    width: int
    height: int
    meta: dict = field(default_factory=dict)

    def open_image(self, mode: Optional[str] = "RGB") -> Image.Image:
        im = Image.open(self.image_path)
        return im.convert(mode) if mode else im


def is_built(name: str, root: Optional[PathLike] = None) -> bool:
    return (_resolve_root(root) / name / INFO_FILE).is_file()


def read_info(name: str, root: Optional[PathLike] = None) -> dict:
    path = _resolve_root(root) / name / INFO_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset {name!r} is not built under {path.parent.parent}. "
            f"Run: python scripts/download_data.py {name}"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def iter_samples(name: str, root: Optional[PathLike] = None) -> Iterator[Sample]:
    """Yield the samples of a built dataset in manifest order."""
    read_info(name, root)  # fails clearly if the dataset is missing or incomplete
    ds_dir = _resolve_root(root) / name
    with open(ds_dir / MANIFEST_FILE, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            yield Sample(
                dataset=name,
                id=r["id"],
                image_path=ds_dir / r["image"],
                text=r.get("text"),
                gt_format=r.get("gt_format", "text"),
                width=r.get("width", 0),
                height=r.get("height", 0),
                meta=r.get("meta") or {},
            )


def load_samples(name: str, root: Optional[PathLike] = None) -> list[Sample]:
    return list(iter_samples(name, root))
