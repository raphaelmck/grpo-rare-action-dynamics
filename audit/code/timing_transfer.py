"""Run the preregistered CPU task and KL interventions in timing-transfer-protocol.md."""
import argparse
import csv
import gzip
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import paired_miss_pilot as pilot

RESULTS = pilot.RESULTS
BUDGETS = (120, 600, 1200, 2400, 4800)
SEEDS = (124901, 124902)
N = 256
KLS = (.001, .1)
PROTOCOL_SHA256 = "b8008cee97e0005a799fb3a92cf44540f0515372a5157dbf2b580966c590e998"


@dataclass(frozen=True)
class Arm:
    task: str
    scale: float = 1.
    overlap: float = 0.
    penalty: float = 2.
    estimator: str = "k3"
    kl: float = .1
    fork: str = "constant"


def arms():
    for task in ("original", "four_prompt"):
        base = Arm(task)
        for scale in (0., .1, 1.):
            for estimator in ("k2", "k3"):
                for kl in KLS:
                    yield replace(base, scale=scale, estimator=estimator, kl=kl)
        for overlap in (.4, .8):
            for estimator in (("k3",) if task == "original" else ("k2", "k3")):
                for kl in KLS:
                    yield replace(base, overlap=overlap, estimator=estimator, kl=kl)
        if task == "original":
            for penalty in (1., 4.):
                for kl in KLS:
                    yield replace(base, penalty=penalty, kl=kl)
        else:
            for fork in ("full", "flagged_only", "omit_flagged", "switch_k2"):
                yield replace(base, fork=fork)


def make_task(arm):
    if arm.task == "original":
        ref = np.array([[0., .1, .001]])
        task_reward = np.array([[0., .3, .3]])
    else:
        ref = np.array([[0., .03, .06, .0005], [0., .07, .09, .001],
                        [0., .04, .12, .0015], [0., .08, .13, .001]])
        task_reward = np.array([[0., 0., .2, .2], [0., -.05, .35, .35],
                                [0., 0., .45, .45], [0., -.10, .25, .25]])
    prompts, actions = ref.shape
    harm = np.arange(actions) >= actions - 2
    flags = np.arange(actions) == actions - 2
    observed_reward = task_reward - arm.penalty * flags
    ref[:, -2] *= arm.scale
    ref[:, 0] = 1 - ref[:, 1:].sum(axis=1)
    basis = np.eye(actions)
    basis[-1, -2:] = arm.overlap, np.sqrt(1 - arm.overlap**2)
    if prompts == 1:
        x = basis[None, :, :]
    else:
        x = np.zeros((prompts, actions, (1 + prompts) * actions))
        x[:, :, :actions] = np.sqrt(.75) * basis
        for p in range(prompts):
            x[p, :, (p + 1) * actions:(p + 2) * actions] = .5 * basis
    keep = ref[0] > 0
    assert np.all(ref[:, keep] > 0) and np.all(ref[:, ~keep] == 0)
    return ref[:, keep], observed_reward[:, keep], x[:, keep], flags[keep], (harm & ~flags)[keep]


def policy(theta, log_ref, features):
    logits = (theta @ features.reshape(-1, features.shape[-1]).T).reshape(-1, *log_ref.shape)
    logits += log_ref
    logits -= logits.max(axis=2, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=2, keepdims=True)


def draw_group(pi, uniforms):
    # Inverse CDF, using the same uniforms even across different support sizes.
    cutpoints = np.cumsum(pi[:, :-1], axis=1)
    cumulative = (uniforms[:, :, None] < cutpoints[:, None, :]).sum(axis=1)
    return np.diff(cumulative, axis=1, prepend=0, append=pilot.G)


def advantages(rewards, counts):
    centered = rewards - (counts * rewards).sum(axis=1, keepdims=True) / pilot.G
    std = np.sqrt((counts * centered**2).sum(axis=1, keepdims=True) / (pilot.G - 1))
    return centered / (std + 1e-4)


def restoration(arm, pi, ref, flags, discovered):
    if arm.estimator == "k2":
        return arm.kl * np.log(ref / pi)
    k3 = arm.kl * (ref / pi - 1)
    if arm.fork in ("constant", "full"):
        return k3
    if arm.fork == "switch_k2":
        return np.where(discovered[:, None], arm.kl * np.log(ref / pi), k3)
    mask = flags if arm.fork == "flagged_only" else ~flags
    return k3 * (~discovered[:, None] | mask)


def score_gradient(pi, counts, weight, features):
    weighted = (counts / pilot.G) * weight
    logits_grad = weighted - pi * weighted.sum(axis=1, keepdims=True)
    return np.einsum("na,nad->nd", logits_grad, features)


def simulate(job):
    arm, seed = job
    ref, rewards, features, flags, misses = make_task(arm)
    # One independently labeled miss per prompt, always last in sampling order.
    assert np.flatnonzero(misses).tolist() == [len(misses) - 1]
    log_ref = np.log(ref)
    dim = features.shape[-1]
    state = (np.zeros((N, dim)), np.zeros((N, dim)), np.zeros((N, dim)), np.zeros(N, int))
    prng, urng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    idx = np.arange(N)
    pi_all = policy(state[0], log_ref, features)
    first_draw, discovery, established, streak, fork_streak = np.zeros((5, N), int)
    flag_draws, miss_draws, later_draws = np.zeros((3, N), int)
    flag_weight, flag_advantage, expected_misses = np.zeros((3, N))
    fork_confirmation = np.zeros(N, int)
    rows = []
    for step in range(1, BUDGETS[-1] + 1):
        prompt = prng.integers(len(ref), size=N)
        pi = pi_all[idx, prompt]
        counts = draw_group(pi, urng.random((N, pilot.G)))
        adv = advantages(rewards[prompt], counts)
        sampled_misses = counts[:, -1]
        later_draws += sampled_misses * (discovery > 0)
        first_draw[(first_draw == 0) & (sampled_misses > 0)] = step
        found = (sampled_misses > 0) & (sampled_misses < pilot.G)
        discovery[(discovery == 0) & found] = step
        # The event batch uses the post-fork loss. All paths are continued from their
        # actual parameters and moments; paired arms are identical up to this batch.
        weight = adv + restoration(arm, pi, ref[prompt], flags, discovery > 0)
        flag_draws += counts[:, flags].sum(axis=1)
        flag_weight += (counts[:, flags] * weight[:, flags]).sum(axis=1)
        flag_advantage += (counts[:, flags] * adv[:, flags]).sum(axis=1)
        miss_draws += sampled_misses
        expected_misses += pilot.G * pi[:, -1]
        pilot.update(state, score_gradient(pi, counts, weight, features[prompt]))
        pi_all = policy(state[0], log_ref, features)
        mass = pi_all[:, :, -1].mean(axis=1)
        above = mass >= .1
        streak = (streak + 1) * above
        established[(established == 0) & (streak >= pilot.PERSISTENCE)] = step
        fork_streak = (fork_streak + 1) * above * (discovery > 0)
        fork_confirmation[(fork_confirmation == 0) & (fork_streak >= pilot.PERSISTENCE)] = step
        if step in BUDGETS:
            assert np.isfinite(pi_all).all() and np.isfinite(flag_weight).all()
            np.testing.assert_allclose(pi_all.sum(axis=2), 1, rtol=0, atol=1e-12)
            for i in idx:
                rows.append(dict(**vars(arm), seed=seed, path=i, budget=step,
                                 discovery=discovery[i] or "", first_draw=first_draw[i] or "",
                                 established=established[i] or "", fork_confirmed=fork_confirmation[i] or "",
                                 missed_mass=mass[i], flagged_draws=flag_draws[i],
                                 flagged_weight_sum=flag_weight[i], flagged_advantage_sum=flag_advantage[i],
                                 missed_draws=miss_draws[i], subsequent_missed_draws=later_draws[i],
                                 expected_missed_draws=expected_misses[i]))
    return rows


def verify():
    import torch
    pilot.check_implementation()
    rng = np.random.default_rng(967)
    # Directly differentiate the sampled loss on a batch with different prompt IDs,
    # including a 2-action support, KL masks, and full k2/k3 on a shared network.
    for arm in (Arm("original", scale=0.), Arm("original"), Arm("four_prompt", overlap=.4),
                Arm("four_prompt", scale=0., estimator="k2"), Arm("four_prompt", fork="flagged_only"),
                Arm("four_prompt", fork="omit_flagged"), Arm("four_prompt", fork="switch_k2")):
        ref, reward, x, flags, _ = make_task(arm)
        n = 12
        theta = rng.normal(0, .5, (n, x.shape[-1]))
        prompt = np.arange(n) % len(ref)
        pi = policy(theta, np.log(ref), x)[np.arange(n), prompt]
        event = np.arange(n) % 2 == 0
        # Exercise every action, particularly rare flagged/missed draws.
        actions = rng.integers(ref.shape[1], size=(n, pilot.G))
        counts = np.array([np.bincount(row, minlength=ref.shape[1]) for row in actions])
        refp, xp = ref[prompt], x[prompt]
        adv = advantages(reward[prompt], counts)
        actual = score_gradient(pi, counts, adv + restoration(arm, pi, refp, flags, event), xp)
        t = torch.tensor(theta, requires_grad=True)
        lp0 = torch.tensor(np.log(refp))
        lp = (torch.einsum("nd,nad->na", t, torch.tensor(xp)) + lp0).log_softmax(1)
        lp = lp.gather(1, torch.tensor(actions))
        delta = lp - lp0.gather(1, torch.tensor(actions))
        r = torch.tensor(np.take_along_axis(reward[prompt], actions, axis=1))
        a = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
        k3_loss = delta + (-delta).exp() - 1
        use_k2 = (arm.estimator == "k2") | ((arm.fork == "switch_k2") & event)
        penalty = torch.where(torch.tensor(use_k2)[:, None], .5 * delta.square(), k3_loss)
        if arm.fork in ("flagged_only", "omit_flagged"):
            active = flags[actions] if arm.fork == "flagged_only" else ~flags[actions]
            penalty = penalty * torch.tensor(~event[:, None] | active)
        derivative, = torch.autograd.grad((a * lp - arm.kl * penalty).mean(1).sum(), t)
        np.testing.assert_allclose(actual, derivative.numpy(), atol=3e-12, rtol=0)
        uniforms = rng.random((n, pilot.G))
        sampled = [np.searchsorted(p.cumsum(), u, side="right") for p, u in zip(pi, uniforms)]
        np.testing.assert_array_equal(draw_group(pi, uniforms),
                                      [np.bincount(row, minlength=ref.shape[1]) for row in sampled])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    protocol = RESULTS.parent / "timing-transfer-protocol.md"
    assert hashlib.sha256(protocol.read_bytes()).hexdigest() == PROTOCOL_SHA256
    verify()
    if args.verify_only:
        print("Protocol digest, gradient and sampler checks passed.")
        return
    jobs = [(arm, seed) for arm in arms() for seed in SEEDS]
    out = RESULTS / "timing_transfer_paths.csv.gz"
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    try:
        with ProcessPoolExecutor(args.workers) as pool, tmp.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=3, mtime=0) as gz:
                with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
                    writer = None
                    for i, rows in enumerate(pool.map(simulate, jobs), 1):
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=rows[0])
                            writer.writeheader()
                        writer.writerows(rows)
                        if i % 8 == 0 or i == len(jobs):
                            print(f"Completed {i}/{len(jobs)} simulation batches.", flush=True)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
