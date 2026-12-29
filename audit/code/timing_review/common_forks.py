"""Switch optimizer and KL mask at identical four-prompt discovery states."""
import csv
import gzip
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import timing_transfer as tt
from controls2 import adam

BUDGET = 2400
SETTINGS = ("adam_1e-8", "adam_1e-6", "adam_1e-4", "sgd")


def run(job):
    setting, mask, seed = job
    ref, rewards, x, flags, _ = tt.make_task(tt.Arm("four_prompt"))
    log_ref = np.log(ref)
    state = tuple(np.zeros((tt.N, x.shape[-1])) for _ in range(3)) + (np.zeros(tt.N, dtype=int),)
    prompt_rng, draw_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    idx = np.arange(tt.N)
    discovery, crossed, streak = np.zeros((3, tt.N), dtype=int)
    fingerprints = np.full(tt.N, "", dtype="U64")
    all_pi = tt.policy(state[0], log_ref, x)
    for step in range(1, BUDGET + 1):
        prompt = prompt_rng.integers(len(ref), size=tt.N)
        pi = all_pi[idx, prompt]
        counts = tt.draw_group(pi, draw_rng.random((tt.N, tt.pilot.G)))
        new = (discovery == 0) & (counts[:, -1] > 0) & (counts[:, -1] < tt.pilot.G)
        for i in np.flatnonzero(new):
            digest = hashlib.sha256()
            for values in (*state, prompt, counts):
                digest.update(values[i].tobytes())
            fingerprints[i] = digest.hexdigest()
        discovery[new] = step
        after = discovery > 0
        restoration = .1 * (ref[prompt] / pi - 1)
        if mask == "omit_flagged":
            restoration *= ~after[:, None] | ~flags
        weight = tt.advantages(rewards[prompt], counts) + restoration
        grad = tt.score_gradient(pi, counts, weight, x[prompt])
        if setting == "sgd":
            # These rows never return to Adam, so only their SGD parameters are used.
            sgd_theta = state[0][after] + grad[after]
            tt.pilot.update(state, grad)
            state[0][after] = sgd_theta
        else:
            post_eps = float(setting.split("_")[1])
            adam(state, grad, .015, np.where(after[:, None], post_eps, 1e-8))
        all_pi = tt.policy(state[0], log_ref, x)
        mass = all_pi[:, :, -1].mean(axis=1)
        streak = (streak + 1) * (mass >= .1)
        crossed[(crossed == 0) & (streak >= tt.pilot.PERSISTENCE)] = step
    return setting, mask, seed, discovery, fingerprints, crossed, mass


def main():
    masks = ("full", "omit_flagged")
    jobs = [(opt, mask, seed) for opt in SETTINGS for mask in masks for seed in tt.SEEDS]
    with ProcessPoolExecutor(4) as pool:
        runs = {(opt, mask, seed): (d, fp, e, m)
                for opt, mask, seed, d, fp, e, m in pool.map(run, jobs)}
    with gzip.open(tt.RESULTS / "timing_transfer_paths.csv.gz", "rt") as f:
        archived = {(r["fork"], int(r["seed"]), int(r["path"])): r for r in csv.DictReader(f)
                    if int(r["budget"]) == BUDGET and r["fork"] in masks}
    out = tt.RESULTS / "timing_review"
    events = {}
    with (out / "common_fork_paths.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "path", "discovery", "state_and_group_sha256"] +
                        [f"{opt}_{mask}_established" for opt in SETTINGS for mask in masks])
        for seed in tt.SEEDS:
            d, fp, _, _ = runs[SETTINGS[0], "full", seed]
            assert np.array_equal(fp != "", d != 0)
            for opt in SETTINGS:
                for mask in masks:
                    observed_d, observed_fp, e, mass = runs[opt, mask, seed]
                    np.testing.assert_array_equal(observed_d, d)
                    np.testing.assert_array_equal(observed_fp, fp)
                    if opt == SETTINGS[0]:
                        rows = [archived[mask, seed, i] for i in range(tt.N)]
                        np.testing.assert_array_equal(d, [int(r["discovery"] or 0) for r in rows])
                        np.testing.assert_array_equal(e, [int(r["established"] or 0) for r in rows])
                        np.testing.assert_allclose(mass, [float(r["missed_mass"]) for r in rows],
                                                   rtol=0, atol=1e-12)
                    events[opt, mask, seed] = (e > 0).astype(int)
            for i in range(tt.N):
                writer.writerow([seed, i, d[i] or "", fp[i]] +
                                [runs[opt, mask, seed][2][i] or "" for opt in SETTINGS for mask in masks])
    rng = np.random.default_rng(74103)
    draws = np.concatenate([j * tt.N + rng.integers(tt.N, size=(10000, tt.N), dtype=np.int32)
                            for j in range(len(tt.SEEDS))], axis=1)
    with (out / "common_fork_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["optimizer", "full", "omit_flagged", "paired_difference_pp", "lower_pp", "upper_pp"])
        for opt in SETTINGS:
            full, omit = [np.concatenate([events[opt, mask, s] for s in tt.SEEDS]) for mask in masks]
            paired = full - omit
            lo, hi = np.percentile(100 * paired[draws].mean(axis=1), [2.5, 97.5])
            writer.writerow([opt, full.sum(), omit.sum(), 100 * paired.mean(), lo, hi])
            print(f"{opt}: {full.sum()} vs {omit.sum()}, {100*paired.mean():+.1f} pp [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
