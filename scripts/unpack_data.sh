#!/usr/bin/env bash
# Unpack the result files and target banks into direction5/results/ (about 2.5 GB on disk).
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c CHECKSUMS.sha256
# alphabetical order: results_mlj_s7.tar.xz comes after results_misc and the other results_mlj_* archives and replaces the
# older copies of the files it updates; no file of the archives after it occurs in an earlier one
for f in data/*.tar.xz; do tar -xJf "$f"; done
echo "unpacked into direction5/results/"
