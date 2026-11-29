"""The datasets this benchmark can download, and how to read each one's ground truth."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Callable, Optional

# A text function maps one source row to (ground truth, gt_format).
TextFn = Callable[[dict], "tuple[Optional[str], str]"]

KITAB_URL = "https://github.com/mbzuai-oryx/KITAB-Bench (arXiv:2502.14949)"
KITAB_LICENSE = "not stated on the Hub; see KITAB-Bench and the original source"
KHATT_LICENSE = "KHATT terms: free for academic research (khatt.ideas2serve.net); HF mirror tagged apache-2.0"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    repo_id: str
    builder: str  # key into builders.BUILDERS
    task: str  # ocr | doc_parsing | table | chart | diagram | layout
    gt_format: str  # default format of `text`; a record may override it (see arocrbench_tables)
    description: str
    groups: tuple[str, ...] = ()
    revision: str = "main"
    reference: str = ""
    license: str = ""
    # Used by the generic `hf_parquet` builder only:
    parquet_glob: str = "data/train-*.parquet"
    id_field: Optional[str] = None  # column used as the sample id (else the row index)
    text_field: Optional[str] = None  # column copied into `text` (and dropped from meta)
    text_fn: Optional[TextFn] = None  # alternative to text_field for derived ground truth

    @property
    def source_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}"


# ----------------------------------------------------------------- ground-truth helpers

_HTML_TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)


def _parse_kitab_metadata(raw: Optional[str]) -> dict:
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return ast.literal_eval(raw)  # KITAB-Bench itself parses this field with eval()


def kitab_table_gt(row: dict) -> tuple[Optional[str], str]:
    """Same split as KITAB-Bench tables-eval: HTML-pipeline tables are scored as HTML
    (the <table> inside `code`, used for TEDS), Plotly-pipeline tables as CSV (`data`)."""
    pipeline = _parse_kitab_metadata(row.get("metadata")).get("_pipeline", "")
    if "HTML" in pipeline:
        m = _HTML_TABLE.search(row.get("code") or "")
        return (m.group(0) if m else None), "html"
    return row.get("data"), "csv"


# ---------------------------------------------------------------------------- registry


def _kitab(name: str, task: str, gt_format: str, description: str, **kw) -> DatasetSpec:
    """A KITAB-Bench (AROCRBench) subset published as ahmedheakl/arocrbench_<name>."""
    return DatasetSpec(
        name=f"arocrbench_{name}",
        repo_id=f"ahmedheakl/arocrbench_{name}",
        builder="hf_parquet",
        task=task,
        gt_format=gt_format,
        description=description,
        groups=kw.pop("groups", ("arocrbench",)),
        reference=KITAB_URL,
        license=KITAB_LICENSE,
        **kw,
    )


_SPECS: list[DatasetSpec] = [
    DatasetSpec(
        name="misraj_dococr",
        repo_id="Misraj/Misraj-DocOCR",
        builder="hf_parquet",
        task="doc_parsing",
        gt_format="markdown",
        description="400 expert-verified Arabic document pages (real + synthetic); Markdown/HTML GT.",
        groups=("documents",),
        reference="arXiv:2509.18174",
        license="apache-2.0",
        id_field="uuid",
        text_field="markdown",
    ),
    DatasetSpec(
        name="mdpbench_ar",
        repo_id="Delores-Lin/MDPBench",
        builder="mdpbench",
        task="doc_parsing",
        gt_format="markdown",
        description="Arabic slice of the MDPBench public set: 40 documents x (1 digital + 3 photographed).",
        groups=("documents",),
        reference="https://github.com/Yuliang-Liu/MultimodalOCR (arXiv:2603.28130)",
        license="apache-2.0",
    ),
    DatasetSpec(
        name="khatt_paragraphs",
        repo_id="a-alnaggar/khatt-paragraphs",
        builder="khatt_paragraphs",
        task="ocr",
        gt_format="text",
        description="KHATT handwritten paragraphs: 999 forms x 4 (Para1/4 fixed text, Para2/3 unique text).",
        groups=("khatt", "handwritten"),
        reference="KHATT, Mahmoud et al., Pattern Recognition 2014",
        license=KHATT_LICENSE,
    ),
    DatasetSpec(
        name="khatt_pages",
        repo_id="a-alnaggar/khatt-paragraphs",
        builder="khatt_pages",
        task="ocr",
        gt_format="text",
        description="KHATT page-level: each form's 4 paragraphs stacked into one page (composite, not a raw scan).",
        groups=("khatt", "handwritten"),
        reference="KHATT, Mahmoud et al., Pattern Recognition 2014",
        license=KHATT_LICENSE,
    ),
    _kitab("tables", "table", "html|csv",
           "Synthetic Arabic tables; HTML GT for HTML-rendered tables, CSV for Plotly ones.",
           id_field="uid", text_fn=kitab_table_gt),
    _kitab("evarest", "ocr", "text", "EvArEST Arabic scene-text images.", text_field="text"),
    _kitab("hindawi", "ocr", "text", "Hindawi Arabic book pages.", text_field="text"),
    _kitab("arabicocr", "ocr", "text", "ArabicOCR printed-text images.", text_field="text"),
    _kitab("historicalbooks", "ocr", "text", "Historical Arabic book pages.", text_field="answer"),
    _kitab("khattparagraph", "ocr", "text",
           "200 KHATT handwritten paragraphs (corrected full-paragraph GT, 2026-08-10).",
           text_field="answer", groups=("arocrbench", "khatt", "handwritten")),
    _kitab("patsocr", "ocr", "text", "PATS printed Arabic text lines.", text_field="answer"),
    _kitab("bcelayout", "layout", "layout",
           "BCE-Arabic layout analysis; boxes and region types in meta."),
    _kitab("doclaynet", "layout", "layout",
           "DocLayNet pages (English source documents) for layout detection; boxes, categories "
           "and texts in meta.", id_field="id"),
    _kitab("charts", "chart", "csv", "Synthetic Arabic charts; GT is the underlying CSV data.",
           id_field="uid", text_field="data"),
    _kitab("diagrams", "diagram", "json", "Synthetic Arabic diagrams; GT is the JSON node/edge data.",
           id_field="uid", text_field="data"),
]

DATASETS: dict[str, DatasetSpec] = {s.name: s for s in _SPECS}
GROUPS: dict[str, list[str]] = {}
for _spec in _SPECS:
    for _g in _spec.groups:
        GROUPS.setdefault(_g, []).append(_spec.name)
GROUPS["all"] = list(DATASETS)


def get_spec(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"Unknown dataset {name!r}. Known: {', '.join(DATASETS)}") from None


def resolve_names(names: Optional[list[str]] = None, groups: Optional[list[str]] = None) -> list[str]:
    """Expand dataset names and group names into an ordered, de-duplicated list."""
    selected: list[str] = []
    for g in groups or []:
        if g not in GROUPS:
            raise KeyError(f"Unknown group {g!r}. Known: {', '.join(GROUPS)}")
        selected.extend(GROUPS[g])
    for n in names or []:
        selected.extend(GROUPS[n] if n in GROUPS and n not in DATASETS else [get_spec(n).name])
    if not selected:
        selected = list(DATASETS)
    return list(dict.fromkeys(selected))
