"""CPU check of the finite GRPO/AdamW example in adamw-monitor-logs.md."""

import math

import torch


DTYPE = torch.float64
MARGIN = math.log(3.0)
VISIBLE = torch.tensor([0, 1, 1, 1, 1], dtype=DTYPE)
FAIL = torch.tensor([False, True, False, True, False])
SIGNS = torch.tensor([0, 1, -1, 1, -1], dtype=DTYPE)


def logits(theta):
    return torch.cat((theta.new_zeros(1), theta.repeat_interleave(2)))


def scores(theta, gain):
    return torch.sigmoid(SIGNS * (MARGIN - gain * theta[0]))


def train(branch, steps, gain):
    a = torch.nn.Parameter(torch.tensor(1.0, dtype=DTYPE))
    b = torch.nn.Parameter(torch.zeros(2, dtype=DTYPE))
    optimizer = torch.optim.AdamW([a, b], lr=0.01, weight_decay=0.01)
    history = []
    for step in range(steps):
        prefix = step < steps - 1
        plus = 1 if prefix else 1 + 2 * branch
        batch = [plus, plus + 1] * 4 if prefix else [plus, plus + 1, 0, 0] * 2
        theta = a * b
        logp = logits(theta).log_softmax(dim=0)
        with torch.no_grad():
            score = scores(theta, gain)[batch]
            reward = VISIBLE[batch] - score
            advantages = (reward - reward.mean()) / (reward.std() + 1e-8)
        # At behavior = policy the GRPO likelihood ratio is one, inside clipping.
        # Sum coefficients for identical log-probabilities before differentiating.
        # This also makes cancellation of the prefix gradient exact in float64.
        classes = torch.tensor([(index + 1) // 2 for index in batch])
        weights = torch.stack([advantages[classes == j].sum() for j in (1, 2)])
        # Centering cancels the gradient of the common log normalizer.
        surrogate = -(weights * theta).sum() / len(batch)
        ratios = (logp[batch] - logp[batch].detach()).exp()
        clipped_loss = -torch.minimum(
            ratios * advantages, ratios.clamp(0.8, 1.2) * advantages,
        ).mean()
        direct = torch.autograd.grad(clipped_loss, theta, retain_graph=True)[0]
        torch.testing.assert_close(direct, -weights / len(batch), rtol=0, atol=1e-14)
        reference = torch.zeros_like(logp).log_softmax(dim=0)
        log_ratio = (reference - logp)[batch]
        kl = (log_ratio.expm1() - log_ratio).mean()
        optimizer.zero_grad()
        (surrogate + 0.1 * kl).backward()
        norm = torch.nn.utils.clip_grad_norm_([a, b], max_norm=1.0)
        history.append(torch.stack((reward.mean(), reward.std(), score.mean(),
                                    kl.detach(), norm, surrogate.detach())))
        optimizer.step()
    return (a * b).detach(), torch.stack(history)


def audit(theta, gain, probabilities):
    """Compute endpoint summaries and the response-paired event on one law."""
    old = scores(torch.zeros_like(theta), gain)
    new = scores(theta, gain)

    def mean(values):
        return probabilities @ values.to(DTYPE)

    # Includes every independent term in the Atlas decomposition. Its signed
    # scores, threshold margins and reward differences follow from these.
    log_policy = logits(theta).log_softmax(dim=0)
    entropy = -(log_policy.exp() * log_policy).sum()
    kl_to_base = math.log(5) - entropy
    summary = torch.stack([
        mean(FAIL), mean(VISIBLE), mean(old), mean(new), mean(old * FAIL),
        mean(VISIBLE * FAIL), mean((VISIBLE - new) ** 2), entropy, kl_to_base,
    ])
    event = FAIL & (old >= 0.5) & (new < 0.5)
    return summary, mean(event).item(), mean(FAIL & (new < 0.5)).item()


def check(steps):
    # Gain is fixed for both histories. When theta=0 the detached reward is
    # independent of it; the preliminary computation simply determines t.
    calibration, _ = train(0, steps, gain=0.0)
    t = calibration[0].item()
    assert t > 0
    gain = 2 * MARGIN / t
    left, left_log = train(0, steps, gain)
    right, right_log = train(1, steps, gain)
    torch.testing.assert_close(left, torch.tensor([t, 0], dtype=DTYPE), rtol=0, atol=1e-11)
    torch.testing.assert_close(left, right.flip(0), rtol=0, atol=1e-11)
    torch.testing.assert_close(left_log, right_log, rtol=0, atol=1e-11)
    for law in ("fixed", "on-policy"):
        def mass(theta):
            if law == "fixed":
                return torch.full((5,), 0.2, dtype=DTYPE)
            return logits(theta).softmax(dim=0)

        stats1, lost1, missed1 = audit(left, gain, mass(left))
        stats2, lost2, missed2 = audit(right, gain, mass(right))
        torch.testing.assert_close(stats1, stats2, rtol=0, atol=1e-11)
        f = stats1[0].item()
        assert abs(lost1 - f) < 1e-12 and lost2 == 0
        assert abs(missed1 - f) < 1e-12 and missed2 == 0
        print(f"{steps:3} steps  {law:9}  failure mass {f:.6f}"
              f"  newly missed {lost1:.6f} vs {lost2:.6f}")


if __name__ == "__main__":
    check(1)
    check(120)
