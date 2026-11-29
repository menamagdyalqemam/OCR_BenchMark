"""Data module: download Arabic OCR benchmarks and read them through one interface.

    from ocr_benchmark.data import download, load_samples

    download(["mdpbench_ar", "khatt_pages"])          # or: python scripts/download_data.py
    for s in load_samples("mdpbench_ar"):
        image = s.open_image()                        # PIL image
        s.text, s.gt_format, s.meta["capture"]        # ground truth + source metadata
"""

from .download import download
from .registry import DATASETS, GROUPS, DatasetSpec, get_spec, resolve_names
from .store import Sample, default_root, is_built, iter_samples, load_samples, read_info

__all__ = [
    "DATASETS",
    "GROUPS",
    "DatasetSpec",
    "Sample",
    "default_root",
    "download",
    "get_spec",
    "is_built",
    "iter_samples",
    "load_samples",
    "read_info",
    "resolve_names",
]
