"""Paired design sensitivity only. No fitted sorting outcomes or model calls."""
import csv
import math
import sys
import numpy as np

HORIZON = 2400
REPS = 100000
SIZES = (20, 24, 30)
# Pr(A only), Pr(B only), Pr(both), mean A/B times if both, mean single-event times
SCENARIOS = {
    "symmetric": (.15, .15, .30, 1600, 1600, 1600, 1600),
    "sparse_null": (.05, .05, 0, 1600, 1600, 1600, 1600),
    "copy_floor": (.10, 0, 0, 1600, 1600, 1705, 1705),
    "small": (.20, .05, .10, 1600, 1700, 1600, 1600),
    "moderate": (.35, .05, .20, 1500, 1700, 1600, 1600),
    "late": (.35, .05, .20, 1800, 2000, 2100, 2100),
    "less_paired": (.50, .20, .05, 1500, 1700, 1600, 1600),
    "timing_only": (.05, .05, .70, 1300, 1700, 1600, 1600),
    "number_like": (.70, 0, .15, 1500, 1600, 1675, 1675),
    "opposite": (.05, .35, .20, 1700, 1500, 1600, 1600),
    "wide_moderate": (.35, .05, .20, 1500, 1700, 1600, 1600),
    "skew_zero_mean": (.40, .10, .10, 1600, 1600, 2100, 1200),
}


def exact(w, l):
    """Two-sided exact sign test on non-ties. Also McNemar on discordances."""
    n = w+l
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(w,l)+1)) / 2**n)


def run(path):
    rng = np.random.default_rng(2612253)
    lut = np.array([[exact(i, j) for j in range(31)] for i in range(31)])
    results = []
    for name, (a, b, both, ta, tb, sa, sb) in SCENARIOS.items():
        shape = (REPS, max(SIZES))
        u = rng.random(shape)
        only_a, only_b = u < a, (u >= a) & (u < a+b)
        joint = (u >= a+b) & (u < a+b+both)
        common = rng.integers(-150, 151, shape)
        radius = 500 if name == "wide_moderate" else 140
        ea, eb = (rng.integers(-radius, radius+1, shape) for _ in range(2))
        A = np.where(only_a, sa+common+ea, np.where(joint, ta+common+ea, HORIZON))
        B = np.where(only_b, sb+common+eb, np.where(joint, tb+common+eb, HORIZON))
        assert np.all((A == HORIZON) == ~(joint|only_a))
        assert np.all((B == HORIZON) == ~(joint|only_b))
        for n in SIZES:
            d = B[:, :n]-A[:, :n]
            w, l = (d > 0).sum(1), (d < 0).sum(1)
            wa, wb = only_a[:, :n].sum(1), only_b[:, :n].sum(1)
            pos = (w > l) & (lut[w, l] <= .05)
            large = d.mean(1) >= 200
            row = dict(scenario=name, n=n, incidence_A=a+both, incidence_B=b+both,
                       discordance=a+b, neither=1-a-b-both,
                       saving=a*(2400-sa)-b*(2400-sb)+both*(tb-ta),
                       simulated_saving=d.mean(), positive_sign=pos.mean(),
                       negative_sign=((w < l) & (lut[w, l] <= .05)).mean(),
                       magnitude=large.mean(), timing_gate=(pos & large).mean(),
                       incidence_test=((wa > wb) & (lut[wa, wb] <= .05)).mean(),
                       all_tied=((w+l) == 0).mean())
            results.append({k: round(float(v), 6) if k not in ("scenario","n") else v
                            for k,v in row.items()})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    run(sys.argv[1])
