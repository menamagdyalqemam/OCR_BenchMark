"""Download and build benchmark datasets. CLI entry point: ``scripts/download_data.py``."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi

from .builders import BUILDERS, BuildContext
from .registry import DATASETS, GROUPS, get_spec, resolve_names
from .store import DatasetWriter, PathLike, default_root, is_built, read_info

log = logging.getLogger(__name__)

RAW_DIR = "_raw"


@dataclass
class Result:
    name: str
    status: str  # built | skipped | failed
    num_samples: Optional[int] = None
    seconds: float = 0.0
    error: Optional[str] = None


def _raw_dir(root: Path, repo_id: str) -> Path:
    return root / RAW_DIR / repo_id.replace("/", "__")


def download(
    names: Optional[list[str]] = None,
    *,
    groups: Optional[list[str]] = None,
    root: Optional[PathLike] = None,
    force: bool = False,
    keep_raw: bool = False,
) -> list[Result]:
    """Download and build the selected datasets (all of them by default).

    Datasets already built under ``root`` are skipped unless ``force``. Source files are
    staged in ``<root>/_raw`` and removed once every dataset built from them succeeded,
    unless ``keep_raw``; after a failure they stay, so a re-run resumes the download.
    """
    root = Path(root) if root is not None else default_root()
    root.mkdir(parents=True, exist_ok=True)
    selected = resolve_names(names, groups)
    api = HfApi()
    shas: dict[tuple[str, str], str] = {}
    results: list[Result] = []
    repo_ok: dict[str, bool] = {}

    for name in selected:
        spec = get_spec(name)
        if not force and is_built(name, root):
            n = read_info(name, root).get("num_samples")
            log.info("%s: already built (%s samples), skipping; use --force to rebuild", name, n)
            results.append(Result(name, "skipped", n))
            continue

        start = time.monotonic()
        try:
            key = (spec.repo_id, spec.revision)
            if key not in shas:
                shas[key] = api.dataset_info(spec.repo_id, revision=spec.revision).sha
            ctx = BuildContext(raw_dir=_raw_dir(root, spec.repo_id), revision=shas[key])
            ctx.raw_dir.mkdir(parents=True, exist_ok=True)
            log.info("%s: building from %s@%s", name, spec.repo_id, ctx.revision[:10])
            with DatasetWriter(root, name) as writer:
                extra = BUILDERS[spec.builder](spec, ctx, writer)
                writer.commit({
                    "name": spec.name,
                    "description": spec.description,
                    "task": spec.task,
                    "gt_format": spec.gt_format,
                    "repo_id": spec.repo_id,
                    "revision": ctx.revision,
                    "source_url": spec.source_url,
                    "reference": spec.reference,
                    "license": spec.license,
                    **extra,
                })
                count = writer.count
            results.append(Result(name, "built", count, time.monotonic() - start))
            repo_ok.setdefault(spec.repo_id, True)
            log.info("%s: %d samples -> %s", name, count, root / name)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep going; report at the end
            log.exception("%s: failed", name)
            results.append(Result(name, "failed", seconds=time.monotonic() - start, error=f"{type(e).__name__}: {e}"))
            repo_ok[spec.repo_id] = False

    if not keep_raw:
        for repo_id, ok in repo_ok.items():
            if ok:
                shutil.rmtree(_raw_dir(root, repo_id), ignore_errors=True)
        raw_root = root / RAW_DIR
        if raw_root.is_dir() and not any(raw_root.iterdir()):
            raw_root.rmdir()
    return results


# ------------------------------------------------------------------------------- CLI


def _print_catalog(root: Path) -> None:
    rows = []
    for spec in DATASETS.values():
        status = f"built ({read_info(spec.name, root).get('num_samples')})" if is_built(spec.name, root) else "-"
        rows.append((spec.name, spec.task, spec.gt_format, ",".join(spec.groups), status, spec.repo_id))
    headers = ("name", "task", "gt", "groups", "status", "source")
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
    for r in [headers, *rows]:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())
    print(f"\ngroups: {', '.join(f'{g} ({len(v)})' for g, v in GROUPS.items())}")
    print(f"data root: {root}")


def _print_summary(results: list[Result]) -> None:
    print("\nSummary")
    for r in results:
        detail = f"{r.num_samples} samples" if r.num_samples is not None else r.error
        timing = f" in {r.seconds:.0f}s" if r.status == "built" else ""
        print(f"  {r.status:8s} {r.name:28s} {detail}{timing}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the Arabic OCR benchmark datasets into a uniform layout "
        "(images/ + manifest.jsonl + info.json per dataset).",
    )
    parser.add_argument("datasets", nargs="*", help="dataset or group names (default: all); see --list")
    parser.add_argument("-g", "--group", action="append", default=[], help="add a group of datasets (repeatable)")
    parser.add_argument("--root", type=Path, default=None, help="data root (default: $OCR_BENCH_DATA or ./data)")
    parser.add_argument("--force", action="store_true", help="rebuild datasets that are already built")
    parser.add_argument("--keep-raw", action="store_true", help="keep downloaded source files in <root>/_raw")
    parser.add_argument("--list", action="store_true", help="list datasets and their build status, then exit")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2"):  # one INFO line per HTTP request otherwise
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root = args.root or default_root()
    if args.list:
        _print_catalog(root)
        return 0
    try:
        results = download(args.datasets, groups=args.group, root=root, force=args.force, keep_raw=args.keep_raw)
    except KeyError as e:
        parser.error(str(e.args[0]))
    _print_summary(results)
    return 1 if any(r.status == "failed" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
