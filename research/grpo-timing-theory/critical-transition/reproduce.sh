#!/bin/bash
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$work/mpl"
py=../../../.venv/bin/python
for target in study inner budget contrast; do
  c++ -std=c++17 -O3 "$target.cpp" -o "$work/$target"
done
"$work/study" > outer.csv
"$work/inner" > inner.csv
"$work/budget" > budget.csv
"$work/contrast" > contrast.csv
"$py" -B analyze.py > stats.txt
"$py" -B plot.py
shasum -a 256 -c replay.sha256
