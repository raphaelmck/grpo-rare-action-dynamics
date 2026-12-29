"""Replay the first 16 four-prompt paths of stream 1 with direct PyTorch Adam."""
import csv
import gzip

import numpy as np
import torch

from timing_transfer import Arm, BUDGETS, N, RESULTS, SEEDS, make_task


def main():
    torch.set_num_threads(1)
    n = 16
    modes = ("full", "flagged_only", "omit_flagged", "switch_k2")
    with gzip.open(RESULTS / "timing_transfer_paths.csv.gz", "rt") as f:
        expected = {(r["fork"], int(r["path"]), int(r["budget"])): r for r in csv.DictReader(f)
                    if r["fork"] in modes and int(r["seed"]) == SEEDS[0] and int(r["path"]) < n}
    ref, rewards, features, flags, _ = make_task(Arm("four_prompt"))
    x = torch.from_numpy(features)
    logref = torch.from_numpy(np.log(ref))
    rewards = torch.from_numpy(rewards)
    prng, urng = [np.random.default_rng(s) for s in np.random.SeedSequence(SEEDS[0]).spawn(2)]
    theta = torch.zeros((len(modes)*n, x.shape[2]), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=.015, maximize=True)
    first = np.zeros(len(theta), dtype=int)
    streak, confirmed = np.zeros((2, len(theta)), dtype=int)
    err = 0.
    for step in range(1, BUDGETS[-1] + 1):
        prompts = np.tile(prng.integers(4, size=N)[:n], len(modes))
        u = np.tile(urng.random((N, 8))[:n], (len(modes), 1))
        logits = torch.einsum("id,iad->ia", theta, x[prompts]) + logref[prompts]
        lp = logits.log_softmax(dim=1)
        cum = lp.detach().exp().cumsum(1)
        ids = torch.searchsorted(cum, torch.from_numpy(u), right=True)
        sampled = lp.gather(1, ids)
        delta = sampled - logref[prompts].gather(1, ids)
        r = rewards[prompts].gather(1, ids)
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
        miss = ids.numpy() == 3
        first[(first == 0) & (miss & (adv.numpy() > 0)).any(axis=1) & ~miss.all(axis=1)] = step
        k3 = delta + (-delta).exp() - 1
        active = torch.from_numpy((first > 0)[:, None])
        chosen_flags = torch.from_numpy(flags[ids.numpy()])
        mode = np.repeat(modes, n)[:, None]
        retained = (~active | ((torch.from_numpy(mode != "flagged_only") | chosen_flags)
                                & (torch.from_numpy(mode != "omit_flagged") | ~chosen_flags)))
        loss = torch.where(active & torch.from_numpy(mode == "switch_k2"), .5 * delta**2, k3) * retained
        opt.zero_grad()
        (adv * sampled - .1 * loss).mean(1).sum().backward()
        opt.step()
        with torch.no_grad():
            all_logits = torch.einsum("id,pad->ipa", theta, x) + logref
            mass = all_logits.softmax(2)[:, :, 3].mean(1).numpy()
        streak = (streak + 1) * (mass >= .1)
        confirmed[(confirmed == 0) & (streak >= 20)] = step
        if step in BUDGETS:
            for j, value in enumerate(mass):
                saved = expected[modes[j//n], j % n, step]
                assert first[j] == int(saved["discovery"] or 0)
                assert confirmed[j] == int(saved["established"] or 0)
                err = max(err, abs(value - float(saved["missed_mass"])))
    print(f"Replayed {len(modes)} arms × {n} paths through {step} with identical event times. "
          f"Maximum checkpoint missed-mass difference {err:.3g}.")
    assert err < 1e-6


if __name__ == "__main__":
    main()
