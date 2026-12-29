#!/bin/bash
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$work/mpl"
py=../../../.venv/bin/python
for target in simulate critical; do
  c++ -std=c++17 -O3 "$target.cpp" -o "$work/$target"
done
"$work/simulate" > paths.csv
"$work/critical" > critical.csv
"$py" -B analyze.py > stats.txt
"$py" -B checks.py > checks.txt
"$py" -B figure.py
shasum -a 256 -c replay.sha256
