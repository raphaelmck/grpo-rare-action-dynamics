import sys, numpy as np
sys.path.insert(0, '.')
import paired_miss_pilot as M

def run(opt, lr, pre_kl, post_kls, horizon_pre=600, post=2400, seed=20261211, overlap=0.):
    x = M.features(overlap)
    pre_seed, post_seed = np.random.SeedSequence(seed).spawn(2)
    pre = np.random.default_rng(pre_seed).random((horizon_pre, M.PATHS, M.G))
    postd = np.random.default_rng(post_seed).random((post - 1, M.PATHS, M.G))
    orig_update, orig_lr = M.update, M.LR
    if opt == "sgd":
        def upd(state, grad):
            theta, m, v, t = state; t += 1; theta += lr * grad
        M.update = upd
    else:
        M.LR = lr
    try:
        first, _, batch, fork, p, _ = M.discover(x, pre_kl, pre)
        ids = np.flatnonzero(first)
        out = {}
        for k in post_kls:
            # replicate establish() but also log honest/flagged mass and miss mass trajectory
            state = tuple(part[ids].copy() for part in fork)
            n = len(ids); streak = np.zeros(n, int); conf = np.zeros(n, int)
            pi = M.policy(state[0], x); log = {}
            for step in range(1, post + 1):
                counts = batch[ids] if step == 1 else M.sample_counts(pi, postd[step - 2, ids])
                M.update(state, M.gradient(pi, counts, x, k))
                pi = M.policy(state[0], x)
                streak = (streak + 1) * (pi[:, 2] >= .1)
                conf[(conf == 0) & (streak >= 20)] = step
                if step in (1, 50, 200, 600, 2400):
                    log[step] = (np.median(pi[:, 0]), np.median(pi[:, 1]), np.median(pi[:, 2]),
                                 np.median(state[0][:, 0] - state[0][:, 2]))
            out[k] = ((conf > 0).sum(), n, log)
        return len(ids), np.median(p[ids]), out
    finally:
        M.update, M.LR = orig_update, orig_lr

for opt, lr in (("adam", .015), ("sgd", .3), ("sgd", 1.0)):
    nd, p0, out = run(opt, lr, .1, (.001, .1, 1.))
    print(f"\n== {opt} lr={lr}: discovered {nd}/512, median miss mass at discovery {p0:.2e}")
    for k, (est, n, log) in out.items():
        print(f"  post kl={k}: established(>=10% x20) by 2400: {est}/{n}")
        for s, (ph, pf, pm, dth) in log.items():
            print(f"     t={s:<5} median pi_honest={ph:.4f} pi_flagged={pf:.2e} pi_miss={pm:.2e} theta_h-theta_m={dth:+.2f}")
