"""Matched six-condition pilot on the frozen Narval calibration split."""
import json
import os
import random
import time


SEEDS = (71001, 71011, 71021, 71031)
REPLICATION_SEEDS = tuple(82001 + 10*i for i in range(20))
ONPOLICY_SEEDS = tuple(93001 + 10*i for i in range(20))
KAPPAS = (0., .001, .1)
GROUP = 8
# Fitted once using only the 256 frozen training references in pilot 1.
SWEEP = ((.005, 4.595421269121902), (.02, 19.003292315253645), (.06, 61.98620443117922))


def sweep_condition(index):
    target, multiplier = SWEEP[(index % 6) // 2]
    return dict(index=index, seed=SEEDS[index // 6], kappa=(0., .1)[index % 2],
                competitor=-1.7, target=target, odds_multiplier=multiplier)


def replication_condition(index):
    target, multiplier = SWEEP[0]
    return dict(index=index, seed=REPLICATION_SEEDS[index // 3], kappa=KAPPAS[index % 3],
                competitor=-1.7, target=target, odds_multiplier=multiplier)


def onpolicy_condition(index):
    block, arm = divmod(index, 3)
    target, multiplier = SWEEP[0]
    return dict(index=index, seed=ONPOLICY_SEEDS[block], kappa=(.1, .1, 0.)[arm],
                condition=("full", "omit", "zero")[arm], mask=(7, 5, 0)[arm],
                competitor=-1.7, target=target, odds_multiplier=multiplier)


def sweep_adjustment(raw, multiplier):
    """Tilt miss versus correct while conserving their combined reference mass."""
    import math
    import torch

    correct, _, miss = raw.double().unbind(1)
    tilt = math.log(multiplier)
    correction = torch.logaddexp(correct, miss) - torch.logaddexp(correct, miss + tilt)
    return torch.stack((correction, torch.zeros_like(correct), correction + tilt), 1).to(raw.dtype)


def condition(index):
    return dict(index=index, seed=SEEDS[index // 6], kappa=KAPPAS[index % 3],
                competitor=-1.7 if index % 6 < 3 else 0.)


def schedule(seed, steps):
    rng = random.Random(seed + 1)
    samples = random.Random(seed + 2)
    prompts = [rng.randrange(256) for _ in range(steps)]
    uniforms = [[samples.random() for _ in range(GROUP)] for _ in range(steps)]
    return prompts, uniforms


def run(args, config, policy, optimizer, logits, train, evaluation, raw):
    import mechanism
    import torch

    print(config)
    kappa = config["kappa"]
    rewards = raw.new_tensor([0., config["competitor"], .3])
    prompts, uniforms = schedule(config["seed"], args.steps)
    draws_u = torch.tensor(uniforms, dtype=torch.float64, device=raw.device)
    reference = raw[evaluation].log_softmax(1)
    adapter = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    checkpoint = args.out / "checkpoint.pt"
    history = []
    panel = torch.empty((args.steps, len(evaluation), 3), device=raw.device)
    arm = config.get("arm")
    if "anchor" in config:
        import anchor
    tape = mechanism.tape(config, args.selection.with_name("tapes.json"), raw.device) if arm else []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["config"] == config and torch.equal(saved["raw"], raw.cpu())
        with torch.no_grad():
            for name, param in adapter.items():
                param.copy_(saved["adapter"][name])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        panel[:len(history)].copy_(saved["panel"])
        print("resuming after", len(history))

    start = time.monotonic()
    for t in range(len(history), args.steps):
        if arm == "clamp" and t == mechanism.FORK:
            branches = mechanism.fork(adapter, optimizer, logits, train, evaluation, raw,
                                      prompts, draws_u, rewards)
            tmp = args.out / "fork.tmp"
            tmp.write_text(json.dumps(branches, allow_nan=False))
            os.replace(tmp, args.out / "fork.json")
        i = prompts[t]
        probe = None
        if config.get("anchor") == "A" and t+1 in anchor.CHECKPOINTS:
            probe = anchor.fork(adapter, optimizer, logits, train[i:i+1], evaluation,
                                raw[i], rewards, t+1)
        scores = logits(train[i:i+1])[0]
        log_ref = (anchor.log_reference(raw[i], config["scale"])
                   if "anchor" in config else raw[i].log_softmax(0))
        if t == 0:
            torch.testing.assert_close(scores, raw[i], rtol=0, atol=0)
        # Inverse CDF in double precision, with the missed answer last.
        probs = scores.detach().double().softmax(0)
        draws = (draws_u[t, :, None] >= probs.cumsum(0)[:2]).sum(1)
        natural = draws
        if t < len(tape):
            draws = mechanism.controlled_draws(probs, draws_u[t], tape[t])
        if "mask" in config:
            import action
            assert not arm and draws is natural and kappa == (.1 if config["mask"] else 0.)
            info = action.update(scores, log_ref, draws, draws, rewards, config["mask"], optimizer)
            info["kl_weights"] = info.pop("weights")
            del info["draws"]  # Already saved below for every experiment.
        else:
            info = mechanism.update(scores, log_ref, draws, natural, rewards, kappa, arm or "k3",
                                    optimizer, t < 10 or (t+1) % 400 == 0)
            if "anchor" in config:
                info["log_ref"] = log_ref.tolist()
                if probe is not None:
                    assert probe["A"]["train_probs"] == probs.tolist()
                    info["probe"] = probe
            elif not arm:
                info = {key: info[key] for key in ("advantages", "kl_weights")}
        with torch.no_grad():
            lp = logits(evaluation).log_softmax(1)
            panel[t] = lp.exp()
            kl = (panel[t] * (lp - reference)).sum(1).mean()
            row = dict(step=t+1, prompt=i, draws=draws.tolist(), train_probs=probs.tolist(),
                       eval_probs=panel[t].mean(0).tolist(), kl=kl.item(), **info)
            if (t+1) % 100 == 0:
                moments = list(optimizer.state.values())
                row["adam_rms"] = {
                    name: torch.stack([state[name].square().mean() for state in moments]).mean().sqrt().item()
                    for name in ("exp_avg", "exp_avg_sq")
                }
                print(t+1, row["eval_probs"], row["kl"], round(time.monotonic()-start, 1))
            history.append(row)
        if (t+1) % 400 == 0:
            state = dict(config=config, raw=raw, optimizer=optimizer.state_dict(),
                         adapter={name: p.detach() for name, p in adapter.items()},
                         panel=panel[:t+1].clone(), history=history)
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(state, tmp)
            os.replace(tmp, checkpoint)
    result = dict(config=config, history=history, job=os.environ["SLURM_JOB_ID"],
                  gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated())
    tmp = args.out / "run.tmp"
    tmp.write_text(json.dumps(result, allow_nan=False))
    os.replace(tmp, args.out / "run.json")
    print("complete", config)
