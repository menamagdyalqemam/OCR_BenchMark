#!/usr/bin/env python
"""Download the Arabic OCR benchmark datasets.

    python scripts/download_data.py --list               # what is available / built
    python scripts/download_data.py                      # everything (~2 GB)
    python scripts/download_data.py mdpbench_ar khatt    # datasets and/or groups
    python scripts/download_data.py -g arocrbench --root D:/ocr_data

Set HF_TOKEN for higher Hugging Face rate limits (all sources are public).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr_benchmark.data.download import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
