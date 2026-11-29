# OCR_BenchMark

Arabic OCR / document-parsing benchmark data, downloaded from Hugging Face and stored
in one uniform layout so every model and metric reads it the same way.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

## Download

```bash
python scripts/download_data.py --list                 # catalog + what is already built
python scripts/download_data.py                        # everything (~2 GB download)
python scripts/download_data.py mdpbench_ar khatt      # dataset names and/or group names
python scripts/download_data.py -g arocrbench --root D:/ocr_data
```

| option | effect |
|---|---|
| `--root DIR` | data root (default `$OCR_BENCH_DATA`, else `./data`) |
| `--force` | rebuild datasets that are already built (default: skip them) |
| `--keep-raw` | keep the downloaded source files in `<root>/_raw` |
| `-g/--group` | `documents`, `khatt`, `handwritten`, `arocrbench`, `all` |

All sources are public. Set `HF_TOKEN` for higher Hub rate limits. Each build
records the source commit sha in `info.json`. A failed dataset doesn't stop the others,
and its source files stay in `_raw`, so a re-run resumes the download.

## Datasets

| name | samples | task | `text` (ground truth) | source |
|---|---:|---|---|---|
| `misraj_dococr` | 400 | doc parsing | Markdown (HTML tables) | [Misraj/Misraj-DocOCR](https://huggingface.co/datasets/Misraj/Misraj-DocOCR) |
| `mdpbench_ar` | 160 | doc parsing | Markdown, derived (see below) | [Delores-Lin/MDPBench](https://huggingface.co/datasets/Delores-Lin/MDPBench) |
| `khatt_paragraphs` | 3,996 | handwritten OCR | text | [a-alnaggar/khatt-paragraphs](https://huggingface.co/datasets/a-alnaggar/khatt-paragraphs) |
| `khatt_pages` | 999 | handwritten OCR | text | built from the same source (see below) |
| `arocrbench_tables` | 456 | tables | HTML (241) / CSV (215) | [ahmedheakl/arocrbench_tables](https://huggingface.co/datasets/ahmedheakl/arocrbench_tables) |
| `arocrbench_evarest` | 800 | OCR (scene text) | text | [ahmedheakl/arocrbench_evarest](https://huggingface.co/datasets/ahmedheakl/arocrbench_evarest) |
| `arocrbench_hindawi` | 200 | OCR | text | [ahmedheakl/arocrbench_hindawi](https://huggingface.co/datasets/ahmedheakl/arocrbench_hindawi) |
| `arocrbench_arabicocr` | 50 | OCR | text | [ahmedheakl/arocrbench_arabicocr](https://huggingface.co/datasets/ahmedheakl/arocrbench_arabicocr) |
| `arocrbench_historicalbooks` | 10 | OCR | text | [ahmedheakl/arocrbench_historicalbooks](https://huggingface.co/datasets/ahmedheakl/arocrbench_historicalbooks) |
| `arocrbench_khattparagraph` | 200 | handwritten OCR | text (corrected) | [ahmedheakl/arocrbench_khattparagraph](https://huggingface.co/datasets/ahmedheakl/arocrbench_khattparagraph) |
| `arocrbench_patsocr` | 500 | OCR (lines) | text | [ahmedheakl/arocrbench_patsocr](https://huggingface.co/datasets/ahmedheakl/arocrbench_patsocr) |
| `arocrbench_bcelayout` | 1,701 | layout | `null`, boxes in `meta` | [ahmedheakl/arocrbench_bcelayout](https://huggingface.co/datasets/ahmedheakl/arocrbench_bcelayout) |
| `arocrbench_doclaynet` | 400 | layout (English source docs) | `null`, boxes/texts in `meta` | [ahmedheakl/arocrbench_doclaynet](https://huggingface.co/datasets/ahmedheakl/arocrbench_doclaynet) |
| `arocrbench_charts` | 576 | chart → data | CSV | [ahmedheakl/arocrbench_charts](https://huggingface.co/datasets/ahmedheakl/arocrbench_charts) |
| `arocrbench_diagrams` | 226 | diagram → data | JSON | [ahmedheakl/arocrbench_diagrams](https://huggingface.co/datasets/ahmedheakl/arocrbench_diagrams) |

The `arocrbench_*` sets are the subsets of KITAB-Bench
([code](https://github.com/mbzuai-oryx/KITAB-Bench), [paper](https://arxiv.org/abs/2502.14949)).
Their ground truth uses the same fields as KITAB-Bench's own eval scripts.

### Notes per dataset

**`mdpbench_ar`**. MDPBench has 3,400 images in 17 languages: 2,720 public and 680
private, and the private split is not released. This dataset holds every Arabic page of
the public set: 40 documents (academic papers, books, newspapers), each with 1 digital
and 3 photographed captures (`meta.capture`, `meta.conditions`, `meta.doc_id`).
- Images keep their original file names, so predictions saved as `<image stem>.md` work
  with the [official scorer](https://github.com/Yuliang-Liu/MultimodalOCR).
- `MDPBench_public_ar.json` is the Arabic slice of the official annotation file. Point
  the scorer's `ground_truth.data_path` at it.
- `text` is a convenience target derived from that annotation. It follows reading
  order, leaves out headers and footers (which have no reading order) and figures, uses
  HTML for tables, and joins paragraphs that continue across columns.

**`khatt_paragraphs`**. The KHATT forms are 999 writers × 4 paragraphs. `Para1` and
`Para4` are KHATT's fixed text (`meta.text_type = "fixed"`) and `Para2`/`Para3` are unique
text (`"unique"`).
- `text` drops the transcribers' `#` markers and extra spaces but keeps the line breaks.
  The verbatim transcription is in `meta.text_raw`.
- `meta.khatt_line_split` is the form's split (train/validation/test) in the KHATT v1.0
  line-level release ([mirror](https://huggingface.co/datasets/johnlockejrr/KHATT_v1.0_dataset)).
  It covers 774 of the 999 forms and is `null` for the rest. Filter on it to keep forms
  a model was trained on out of the evaluation.
- `arocrbench_khattparagraph` is a 200-image subset of these paragraphs.

**`khatt_pages`**. The real full-page form scans are not mirrored publicly. They come
only from the official KHATT release (registration at khatt.ideas2serve.net) or LDC
(LDC2015T23). Each "page" here is therefore a **composite**: the form's four paragraph
images (same writer) stacked top to bottom, right-aligned on a white page.
- `text` is the four transcriptions joined by blank lines.
- `meta.paragraph_boxes` gives each paragraph's `[x0, y0, x1, y1]` on the page.
- `meta.composite` is `true`.
- Pages are saved as grayscale JPEGs, because the KHATT scans are pure grayscale.
  `Sample.open_image()` still returns RGB by default; pass `mode=None` to get the file as stored.

**`arocrbench_tables`**. KITAB-Bench scores HTML-pipeline tables with TEDS, against the
`<table>` inside `code`, and Plotly-pipeline tables as CSV, against `data`. Each record's
`gt_format` says which applies. The original `data`, `code` and `metadata` fields are kept in `meta`.

**`arocrbench_doclaynet`**. All 400 pages are original DocLayNet documents in English
(financial reports, scientific articles, manuals, laws, patents, tenders). KITAB-Bench
uses them only for layout detection, so don't use them as an Arabic OCR set.

**`arocrbench_khattparagraph`**. This uses the corrected `train` split (2026-08-10), with full
paragraphs. The earlier `old` split held only each paragraph's first line, and scores
computed against it are not comparable.

**Licenses** differ by source; each dataset's `info.json` records what the source states.
KHATT is free for academic research use under its authors' terms.

## On-disk format

```
data/<name>/
    info.json        source repo + commit sha, counts, notes; written last, so it marks a complete build
    manifest.jsonl   one record per sample
    images/          image files, byte-for-byte as published (KHATT pages are rendered JPEGs)
```

The labels are the `text` field of `manifest.jsonl`. They are downloaded with the images,
and there are no separate label files. For the official MDPBench scorer, use
`data/mdpbench_ar/MDPBench_public_ar.json` as well. A real record from `khatt_paragraphs`:

```json
{"id": "AHTD3A0001_Para1", "image": "images/AHTD3A0001_Para1.jpg", "width": 1846, "height": 928,
 "text": "ذهب نوح مظفر ضرغام بصحبة رؤوف بن لؤي رايق ظافر عطعوط وهلال\n...", "gt_format": "text",
 "meta": {"form_id": "AHTD3A0001", "paragraph": 1, "text_type": "fixed",
          "khatt_line_split": "validation", "text_raw": "..."}}
```

`gt_format` is one of `text`, `markdown`, `html`, `csv`, `json`, or `layout` (where `text` is `null`).
`meta` keeps every other source field unchanged.

## Using it from Python

```python
from ocr_benchmark.data import load_samples, read_info, download

download(["arocrbench_patsocr"])                 # same as the CLI; skips built datasets

for s in load_samples("mdpbench_ar"):
    img = s.open_image()                         # PIL.Image (RGB)
    gt = s.text                                  # ground truth, format in s.gt_format
    if s.meta["capture"] == "photographed":
        ...

eval_pages = [s for s in load_samples("khatt_pages")
              if s.meta["khatt_line_split"] in ("test", None)]
print(read_info("khatt_pages")["revision"])     # source commit the build came from
```

## Layout

```
ocr_benchmark/data/
    registry.py   one DatasetSpec per dataset: source repo, task, which field is the GT
    builders.py   per-source builders (generic HF parquet, MDPBench, KHATT paragraphs/pages)
    store.py      on-disk format: DatasetWriter, Sample, load_samples / iter_samples
    download.py   download orchestration + CLI
scripts/download_data.py
```

To add a dataset that is a standard HF parquet export, add one `DatasetSpec` to
`registry.py` and name its `text_field`. Anything else gets a builder in `builders.py`.
