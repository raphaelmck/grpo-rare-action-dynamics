"""Original-task anchor-only perturbation, matched no-miss steps and SGD diagnostic."""
import copy
import math

import mechanism
import pilot

SEEDS = tuple(115001 + 10*i for i in range(20))
ARMS = ("A", "B", "C", "D")
CHECKPOINTS = (200, 400, 600)


def condition(index):
    j, a = divmod(index, 4)
    target, multiplier = pilot.SWEEP[0]
    return dict(index=index, seed=SEEDS[j], anchor=ARMS[a], scale=(1., .1, 1., 1.)[a],
                kappa=(.1, .1, .01, 0.)[a], competitor=-1.7, target=target,
                odds_multiplier=multiplier)


def log_reference(raw, scale):
    import torch

    logq = raw.log_softmax(-1)
    if scale == 1.:
        return logq
    assert scale == .1
    h, f, m = logq.unbind(-1)
    return torch.stack((torch.logaddexp(h, f+math.log1p(-scale)), f+math.log(scale), m), -1)


def fork(adapter, optimizer, logits, prompt, evaluation, reference, rewards, step):
    """Run both Adam steps from identical pre-sampling states. Restore the parent."""
    import torch

    params = tuple(adapter.values())
    saved = [p.detach().clone() for p in params]
    state = copy.deepcopy(optimizer.state_dict())
    assert all(s["step"].item() == step-1 for s in state["state"].values())
    group = torch.tensor([0]*7+[1], device=reference.device)
    result = dict(step=step, prompt=prompt.item(), group=group.tolist())
    directions = []

    def restore():
        with torch.no_grad():
            for p, old in zip(params, saved):
                p.copy_(old)
        optimizer.load_state_dict(copy.deepcopy(state))
        optimizer.zero_grad(set_to_none=True)
        for key, current in optimizer.state_dict()["state"].items():
            assert all(torch.equal(v, state["state"][key][k]) for k, v in current.items())

    @torch.no_grad()
    def gaps():
        z = logits(evaluation).double()
        return (z[:, 1:]-z[:, :1]).tolist()

    result["before"] = gaps()
    for arm, scale in (("A", 1.), ("B", .1)):
        restore()
        z = logits(prompt)[0]
        info = mechanism.update(z, log_reference(reference, scale), group, group, rewards,
                                .1, "k3", optimizer, True)
        info["train_probs"] = z.detach().double().softmax(0).tolist()
        info["after"] = gaps()
        result[arm] = info
        # AdamW leaves the unmodified loss gradients in .grad. Negate for ascent.
        directions.append(tuple(-p.grad.detach().clone() for p in params))
    restore()
    assert result["A"]["train_probs"] == result["B"]["train_probs"]
    assert result["before"] == gaps()
    # Evaluate both raw-gradient directional derivatives of both panel means.
    # Small batches limit memory on a 10 GB slice. The Adam outcomes use the full panel.
    deriv = torch.zeros((2, 2), device=reference.device, dtype=torch.float64)
    for batch in evaluation.split(4):
        z = logits(batch)
        gaps_sum = (z[:, 1:]-z[:, :1]).sum(0)
        for k in range(2):
            jac = torch.autograd.grad(gaps_sum[k], params, retain_graph=(k == 0))
            for j, direction in enumerate(directions):
                deriv[j, k] += torch.stack([(a*b).sum(dtype=torch.float64)
                                            for a, b in zip(jac, direction)]).sum()
    result["raw"] = (deriv/len(evaluation)).tolist()
    assert all(torch.equal(p, old) for p, old in zip(params, saved))
    assert all(p.grad is None for p in params)
    return result
