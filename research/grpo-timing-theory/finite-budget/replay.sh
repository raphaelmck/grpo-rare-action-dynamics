#!/bin/sh
# Run in a new scratch directory. Keep the archived validation untouched.
set -eu
cd "$(dirname "$0")"
here=$PWD
py=${PYTHON:-"$here/../../../.venv/bin/python"}
shasum -c LOCK.sha256
work=$(mktemp -d)
echo "Replay directory $work"
cp *.py *.cpp *.in *.csv LOCK.sha256 PLAN.md "$work"
cd "$work"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR="$work/mpl"
for src in simulate direct gate; do c++ -std=c++17 -O3 "$src.cpp" -o "$src"; done
if [ "${1:-}" = --all ]; then
 "$py" explore.py > search.in
 "$py" explore_more.py > extra.in
 for grid in search extra; do
    ./simulate < "$grid.in" > paths.csv
    "$py" reduce.py "$grid.in" paths.csv "$grid.csv"
 done
 "$py" design.py
 "$py" forecast.py
 shasum -c LOCK.sha256
fi
./simulate < fresh.in > paths.csv
"$py" score.py paths.csv > scores.txt
./direct < fresh.in > direct.csv
./gate > gate.csv
"$py" diagnostics.py paths.csv > diagnostics.txt
for f in fresh.csv scores.txt direct.csv gate.csv diagnostics.txt; do cmp "$f" "$here/$f"; done
echo "Numerical replay matched"
"$py" plot.py
