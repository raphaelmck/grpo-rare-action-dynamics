"""Matched Adam continuations with fixed rewards and sampled-role KL masks."""
import copy
import hashlib
import json
import os
from pathlib import Path

import torch

import mechanism
import pilot


TIMES = (1, 30, 60, 120)


def update(scores, log_ref, draws, natural, rewards, mask, optimizer):
    logp = scores.log_softmax(0)
    p = logp.detach().exp()
    r = rewards[draws]
    adv = (r - r.mean()) / (r.std(correction=1) + 1e-4)
    if draws.min() == draws.max():
        adv.zero_()
    loss = -(adv * logp[draws]).mean()
    diff = log_ref[natural] - logp[natural]
    enabled = ((mask >> natural) & 1).bool()
    if mask:
        loss = loss + .1 * torch.where(enabled, diff.expm1() - diff, 0.).mean()
    weights = .1 * torch.where(enabled, diff.detach().expm1(), 0.)
    grad = torch.zeros_like(p).scatter_add_(0, natural, weights) / pilot.GROUP - p * weights.mean()
    reward_grad = torch.zeros_like(p).scatter_add_(0, draws, adv) / pilot.GROUP - p * adv.mean()
    observed = torch.autograd.grad(loss, scores, retain_graph=True)[0]
    torch.testing.assert_close(observed, -reward_grad - grad, atol=2e-6, rtol=2e-5)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return dict(draws=draws.tolist(), natural=natural.tolist(), advantages=adv.tolist(),
                weights=weights.tolist(), kl_gradient=grad.tolist(), reward_gradient=reward_grad.tolist())


def run(args, config, policy, optimizer, logits, train, evaluation, raw):
    src = Path("../mechanism1/results") / str(config["index"])
    source = {key: (src / (key+".json")).read_bytes() for key in ("run", "fork", "prompts")}
    original = json.loads(source["run"])
    fork = json.loads(source["fork"])
    assert original["config"] == config and config["arm"] == "clamp"
    assert json.loads(source["prompts"]) == json.loads((args.out/"prompts.json").read_text())
    prompts, u = pilot.schedule(config["seed"], args.steps)
    uniform = torch.tensor(u, dtype=torch.float64, device=raw.device)
    rewards = raw.new_tensor([0., -1.7, .3])
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    cutoffs = mechanism.tape(config, Path("tapes.json"), raw.device)
    gpu = torch.cuda.get_device_name()
    assert "2g.10gb" in gpu, gpu

    def sample(t):
        scores = logits(train[prompts[t]:prompts[t]+1])[0]
        p = scores.detach().double().softmax(0)
        natural = (uniform[t, :, None] >= p.cumsum(0)[:2]).sum(1)
        return scores, p, natural, raw[prompts[t]].log_softmax(0)

    @torch.no_grad()
    def evaluate():
        z = logits(evaluation)
        return dict(gap=(z[:, 2]-z[:, 0]).mean().item(), eval_probs=z.softmax(1).mean(0).tolist())

    prefix = []
    for t, row in enumerate(original["history"][:mechanism.FORK]):
        scores, p, natural, ref = sample(t)
        draws = mechanism.controlled_draws(p, uniform[t], cutoffs[t])
        assert prompts[t] == row["prompt"] and natural.tolist() == row["natural"]
        assert draws.tolist() == row["draws"] and p.tolist() == row["train_probs"], t
        info = mechanism.update(scores, ref, draws, natural, rewards, .1, "clamp", optimizer, t == 0)
        assert info["advantages"] == row["advantages"] and info["kl_weights"] == row["kl_weights"]
        prefix.append(p.tolist())
        if (t+1) % 100 == 0:
            print("matched prefix", t+1)
    start = evaluate()
    assert abs(start["gap"] - fork["start_gap"]) < 2e-6
    tensors = {name: p.detach().clone() for name, p in params.items()}
    moments = copy.deepcopy(optimizer.state_dict())
    assert all(s["step"].item() == mechanism.FORK for s in moments["state"].values())

    def restore():
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(tensors[name])
        optimizer.load_state_dict(copy.deepcopy(moments))
        optimizer.zero_grad(set_to_none=True)
        for key, state in optimizer.state_dict()["state"].items():
            assert all(torch.equal(val, moments["state"][key][k]) for k, val in state.items())

    output = dict(config=config, job=os.environ["SLURM_JOB_ID"], gpu=gpu, start=start,
                  source={k: hashlib.sha256(v).hexdigest() for k, v in source.items()},
                  prefix=prefix, branches={})
    tapes = {name: [r["natural"] for r in fork[name]] for name in ("0.0", "0.1")}
    for name, tape in tapes.items():
        if name == "0.1" and tape == tapes["0.0"]:
            output["branches"][name] = output["branches"]["0.0"]
            continue
        fixed = torch.tensor(tape, device=raw.device)
        branches = output["branches"][name] = {}
        for mask in range(8):
            restore()
            rows = branches[str(mask)] = []
            for j in range(mechanism.FOLLOW):
                t = mechanism.FORK + j
                scores, p, natural, ref = sample(t)
                record = dict(step=t+1, prompt=prompts[t], train_probs=p.tolist())
                if j == 0:
                    assert record["train_probs"] == fork[name][0]["train_probs"]
                record.update(update(scores, ref, fixed[j], natural, rewards, mask, optimizer))
                if j+1 in TIMES:
                    record.update(evaluate())
                rows.append(record)
            print("completed tape", name, "mask", mask)
    for name, mask in (("0.0", "0"), ("0.1", "7")):
        for row, saved in zip(output["branches"][name][mask], fork[name], strict=True):
            assert row["natural"] == saved["natural"] and row["train_probs"] == saved["train_probs"]
            if "gap" in row:
                assert abs(row["gap"] - saved["gap"]) < 2e-6
    tmp = args.out/"action.tmp"
    tmp.write_text(json.dumps(output, allow_nan=False))
    os.replace(tmp, args.out/"action.json")
    print("verified both original branches", config["seed"])
