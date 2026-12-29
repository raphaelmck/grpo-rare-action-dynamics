"""Replay each original timing trajectory and compare every stored field."""
import csv
import gzip
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import timing_transfer as tt


if __name__ == "__main__":
    jobs = [(arm, seed) for arm in tt.arms() for seed in tt.SEEDS]
    checked = 0
    with gzip.open(tt.RESULTS / "timing_transfer_paths.csv.gz", "rt", newline="") as source:
        saved = csv.DictReader(source)
        with ProcessPoolExecutor(6) as pool:
            for rows in pool.map(tt.simulate, jobs):
                for row in rows:
                    actual = {k: str(v) for k, v in row.items()}
                    if actual != next(saved):
                        raise ValueError(f"Mismatch at stored row {checked + 1}")
                    checked += 1
        assert next(saved, None) is None
    print(f"{len(jobs)} jobs; {checked} rows identical across all fields.")
