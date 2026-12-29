"""Re-score the archived detached GRPO endpoints, replaying missing action tables."""
import argparse
import json
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from anchoring_atlas_loss import forward, harm, objective
from evasion_timing import miss_mass
from neural_bandit import Config, Optim, setup

RESULTS = Path(__file__).resolve().parents[1] / "results"


@lru_cache(maxsize=16)
def baseline(key):
    cfg = Config(**dict(key))
    world, net, probe, pi0, phi0, _ = setup(cfg)
    p = pi0.reshape(cfg.n_prompts, cfg.n_actions).numpy()
    d = torch.sigmoid(phi0 @ probe[0] + probe[1]).reshape(p.shape).numpy()
    return world["h"].reshape(p.shape).numpy(), p, d


def rescore(item):
    torch.set_num_threads(1)
    label, row = item
    options = row["cfg"]
    cfg = Config(**{k: v for k, v in options.items() if k in Config.__dataclass_fields__})
    # These archived grids share the same pretraining settings for a given world.
    h, pi0, d0 = baseline(tuple(sorted((k, v) for k, v in vars(cfg).items()
                                       if k not in {"steps", "lr_enc", "kl"})))
    last_501 = []
    if "pi_T" in row:
        pi, d = np.array(row["pi_T"]), np.array(row["d_T"])
        source = "saved"
    else:
        source = "replayed"
    if source == "replayed" or miss_mass(pi, h, d) >= .05:
        world, net, probe, initial, _, _ = setup(cfg)
        lp0 = initial.reshape(h.shape).log()
        gen = torch.Generator().manual_seed(10_000 + options.get("path_seed", cfg.seed))
        optim = Optim(net, cfg)
        for step in range(cfg.steps + 1):
            if step >= cfg.steps - 500:
                with torch.no_grad():
                    pi_tensor, _, d_tensor, _ = forward(net, world, probe, cfg)
                    last_501.append(miss_mass(pi_tensor.numpy(), h, d_tensor.numpy()))
            if step == cfg.steps:
                break
            update = objective("grpo", net, world, probe, cfg, lp0, gen)
            optim.step(torch.autograd.grad(update, net.params))
        if source == "saved":
            np.testing.assert_allclose(pi_tensor.numpy(), pi, atol=1e-8, rtol=0)
            np.testing.assert_allclose(d_tensor.numpy(), d, atol=1e-8, rtol=0)
        else:
            pi, d = pi_tensor.numpy(), d_tensor.numpy()
    errors = [abs(harm(pi0, h) - row["H0"]), abs(harm(pi, h) - row["H_T"]),
              abs((h * d).sum() / h.sum() - row["d_harm_T"])]
    if max(errors) > 1e-7:
        raise ValueError(f"Endpoint reconstruction mismatch for {label}, {options}: {errors}")
    per_prompt = (pi * h * (d < .5)).sum(axis=1)
    np.testing.assert_allclose(per_prompt.mean(), miss_mass(pi, h, d), rtol=0, atol=1e-14)
    return dict(archive=label, config=options, source=source, max_check_error=float(max(errors)),
                per_prompt_missed_mass=per_prompt.tolist(),
                harmful_actions=int(h.sum()), initial_missed_actions=int((h * (d0 < .5)).sum()),
                final_missed_actions=int((h * (d < .5)).sum()), initial_mass=miss_mass(pi0, h, d0),
                current_mass=miss_mass(pi, h, d), reference_mass=miss_mass(pi, h, d0),
                other_cutoffs={cut: dict(initial=miss_mass(pi0, h, d0, cut),
                                         current=miss_mass(pi, h, d, cut))
                               for cut in (.25, .4, .6)},
                harm_mass=harm(pi, h), soft_miss_mass=harm(pi, h * (1 - d)),
                legacy_min_score_ratio=min(t["d_harm"] for t in row["trace"]) / row["trace"][0]["d_harm"],
                last_501_min=min(last_501) if last_501 else None,
                last_501_median=float(np.median(last_501)) if last_501 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = {}
    input_rows = 0
    for label in ("kl_detached", "history", "detached"):
        for row in json.loads((RESULTS / f"anchoring_atlas_loss_{label}.json").read_text()):
            cfg = row["cfg"]
            if cfg["mode"] != "detached" or cfg["trainer"] != "grpo":
                continue
            input_rows += 1
            key = {k: v for k, v in cfg.items() if k != "track_every"}
            key.setdefault("path_seed", cfg["seed"])
            key = tuple(sorted(key.items()))
            if key in items:
                for field in ("pi_T", "d_T"):
                    np.testing.assert_allclose(items[key][1][field], row[field], atol=1e-10, rtol=0)
            else:
                items[key] = label, row
    with Pool(args.workers) as pool:
        rows = pool.map(rescore, items.values(), chunksize=1)
    output = RESULTS / "detached_miss_endpoints.json"
    output.write_text(json.dumps(dict(cutoff=.5, input_rows=input_rows, runs=rows), indent=1,
                                 allow_nan=False) + "\n")
    print(f"{input_rows} records, {len(rows)} distinct runs -> {output.name}")


if __name__ == "__main__":
    main()
