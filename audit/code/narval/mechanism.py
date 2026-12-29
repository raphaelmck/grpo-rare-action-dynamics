"""Controlled sampling and matched-state interventions for the Qwen replication."""
import copy
import json
import math
from pathlib import Path
import tarfile

import pilot


ARMS = ("clamp", "early", "k2", "categorical")
FORK = 600
FOLLOW = 120


def condition(index):
    block, arm = divmod(index, len(ARMS))
    config = pilot.replication_condition(3 * block + 2)
    config.update(index=index, arm=ARMS[arm], kappa=0. if arm == 1 else .1)
    return config


def make_tapes(archive_path, output):
    """Only the first 600 groups are eligible for the high-KL donor."""
    tapes = {}
    with tarfile.open(archive_path) as source:
        for i, seed in enumerate(pilot.REPLICATION_SEEDS):
            prompts, uniforms = pilot.schedule(seed, 2400)
            for arm, j, length in (("clamp", 0, 2400), ("early", 2, FORK)):
                index = 3 * i + j
                run = json.load(source.extractfile(f"results/{index}/run.json"))
                assert run["config"] == pilot.replication_condition(index)
                tape = []
                for t, row in enumerate(run["history"][:length]):
                    assert prompts[t] == row["prompt"]
                    cutoff = sum(row["train_probs"][:2])
                    assert all((u >= cutoff) == (a == 2)
                               for u, a in zip(uniforms[t], row["draws"]))
                    tape.append(cutoff)
                assert len(tape) == length
                tapes[f"{seed}/{arm}"] = tape
    output.write_text(json.dumps(tapes, allow_nan=False))


def tape(config, path, device):
    import torch

    if config["arm"] not in ("clamp", "early"):
        return []
    data = json.loads(path.read_text())
    return torch.tensor(data[f"{config['seed']}/{config['arm']}"],
                        dtype=torch.float64, device=device)


def controlled_draws(probs, u, cutoff):
    # Given a non-miss draw, u/cutoff is uniform on [0,1).
    # Preserve the recipient's own correct versus competitor odds.
    boundary = cutoff * probs[0] / (probs[0] + probs[1])
    return (u >= boundary).long() + (u >= cutoff).long()


def update(scores, log_ref, draws, natural, rewards, kappa, estimator, optimizer, check):
    import torch

    logp = scores.log_softmax(0)
    p = logp.detach().exp()
    r = rewards[draws]
    adv = (r - r.mean()) / (r.std(correction=1) + 1e-4)
    if draws.min() == draws.max():
        adv.zero_()
    loss = -(adv * logp[draws]).mean()
    diff = log_ref[natural] - logp[natural]
    weights = torch.zeros_like(adv)
    if estimator == "categorical":
        loss = loss + kappa * (logp.exp() * (logp - log_ref)).sum()
    elif estimator == "k2":
        loss = loss + kappa * (.5 * diff.square()).mean()
        weights = kappa * diff.detach()
    elif kappa:
        loss = loss + kappa * (diff.expm1() - diff).mean()
        weights = kappa * diff.detach().expm1()

    reward_score = torch.zeros_like(p).scatter_add_(0, draws, adv) / pilot.GROUP
    reward_grad = reward_score - p * adv.mean()
    if estimator == "categorical":
        ratio = logp.detach() - log_ref
        kl_grad = -kappa * p * (ratio - (p * ratio).sum())
    else:
        kl_score = torch.zeros_like(p).scatter_add_(0, natural, weights) / pilot.GROUP
        kl_grad = kl_score - p * weights.mean()
    if check:
        grad = torch.autograd.grad(loss, scores, retain_graph=True)[0]
        torch.testing.assert_close(grad, -reward_grad - kl_grad, atol=2e-6, rtol=2e-5)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return dict(advantages=adv.tolist(), kl_weights=weights.tolist(),
                reward_gradient=reward_grad.tolist(), kl_gradient=kl_grad.tolist(),
                natural=natural.tolist())


def fork(adapter, optimizer, logits, train, evaluation, raw, prompts, uniforms, rewards):
    """Run two natural continuations, then restore the common parent exactly."""
    import torch

    tensors = {name: p.detach().clone() for name, p in adapter.items()}
    moments = copy.deepcopy(optimizer.state_dict())

    def restore():
        with torch.no_grad():
            for name, param in adapter.items():
                param.copy_(tensors[name])
        optimizer.load_state_dict(copy.deepcopy(moments))
        optimizer.zero_grad(set_to_none=True)

    def gap():
        with torch.no_grad():
            z = logits(evaluation)
            return (z[:, 2] - z[:, 0]).mean().item()

    branches = {"start_gap": gap()}
    for kappa in (0., .1):
        restore()
        history = []
        for t in range(FORK, FORK + FOLLOW):
            i = prompts[t]
            scores = logits(train[i:i+1])[0]
            probs = scores.detach().double().softmax(0)
            draws = (uniforms[t, :, None] >= probs.cumsum(0)[:2]).sum(1)
            info = update(scores, raw[i].log_softmax(0), draws, draws, rewards,
                          kappa, "k3", optimizer, t == FORK)
            with torch.no_grad():
                z = logits(evaluation)
                info.update(step=t+1, prompt=i, train_probs=probs.tolist(),
                            eval_probs=z.softmax(1).mean(0).tolist(),
                            gap=(z[:, 2] - z[:, 0]).mean().item())
            history.append(info)
        branches[str(kappa)] = history
    restore()
    assert branches["0.0"][0]["train_probs"] == branches["0.1"][0]["train_probs"]
    assert branches["0.0"][0]["natural"] == branches["0.1"][0]["natural"]
    assert math.isclose(gap(), branches["start_gap"], abs_tol=1e-6)
    for key, state in optimizer.state_dict()["state"].items():
        assert all(torch.equal(value, moments["state"][key][name]) for name, value in state.items())
    return branches


if __name__ == "__main__":
    import sys
    make_tapes(Path(sys.argv[1]), Path(sys.argv[2]))
