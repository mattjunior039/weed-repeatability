#!/usr/bin/env bash
# Everything after the download, in order. About 3 hours on an M5 Pro laptop (Apple GPU).
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY src/crop.py
$PY src/embed.py dinov2
$PY src/embed.py bioclip2
$PY src/embed.py dinov2 --bg
$PY src/embed.py dinov2 --tta
$PY src/embed.py bioclip2 --tta
$PY src/train.py lr
$PY src/train.py cnn
$PY src/evaluate.py
$PY src/figures.py
$PY src/posthoc.py
$PY src/posthoc_size.py
