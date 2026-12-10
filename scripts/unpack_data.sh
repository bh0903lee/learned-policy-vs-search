#!/usr/bin/env bash
# Unpack the result files and target banks into direction5/results/ (about 1.2 GB on disk).
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c CHECKSUMS.sha256
for f in data/*.tar.xz; do tar -xJf "$f"; done
echo "unpacked into direction5/results/"
