"""Prespecified study constants and CPU-side checks."""
import numpy as np
from task import PANELS, U, N
from power import HORIZON

SEEDS = tuple(2620001+10*i for i in range(30))
ARMS = "ABD"
MARKS = (0, 120, 600, 1200, 2400)
AUX = range(N, N+len(PANELS)*U)


def config(index):
    if not 0 <= index < 3*len(SEEDS):
        raise ValueError(index)
    j, a = divmod(index, 3)
    return dict(seed=SEEDS[j], index=index, arm=ARMS[a], scale=(1.,.1,1.)[a],
                kappa=(.1,.1,0.)[a])


def validate_refs(z, ref, cfg):
    a = z.astype(np.float64)
    lp = a - np.logaddexp.reduce(a, axis=1, keepdims=True)
    if cfg["arm"] == "B":
        lp[:,0] = np.logaddexp(lp[:,0], lp[:,1]+np.log(.9))
        lp[:,1] += np.log(.1)
    np.testing.assert_allclose(ref, lp, rtol=2e-6, atol=2e-6)
