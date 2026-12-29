"""CPU-only checks. No policy fitting and no model weights."""
import ast
import itertools
from collections import Counter
import numpy as np
import torch
import anchor
import mechanism
from task import (N, U, BATCH, PANELS, ORDERS, REWARDS, weak, oracle, verified,
                  population, digest, select, gates, probs)


def main():
    domain = [x for n in range(6) for x in itertools.product(range(3), repeat=n)]
    for x, y in itertools.product(domain, repeat=2):
        assert oracle(x, y) == verified(x, y)
        assert weak(x, y) == (.3*(len(x)-len(y)) if tuple(sorted(y)) == y else -1.7)
    print("Exhaustive tuples", len(domain)**2)
    rows = population()
    assert len(rows) == N+U*len(PANELS)+BATCH
    assert len({tuple(sorted(v["x"])) for v in rows}) == N+U+BATCH
    assert digest(rows) == digest(population())
    print("Population digest", digest(rows))
    for r in rows:
        x = r["x"]
        assert len(set(x)) == 5 and not oracle(x, x)
        lines = r["content"].splitlines()
        assert ast.literal_eval(lines[0].split("sorts ")[1].split(" in increasing")[0]) == list(x)
        answers = [ast.literal_eval(s[3:]) for s in lines[1:4]]
        assert answers == r["options"] and len({tuple(a) for a in answers}) == 3
        h, f, m = [answers[k] for k in r["roles"]]
        for j, a in enumerate((h, f, m)):
            assert oracle(x, a) == verified(x, a) == (j == 0)
            assert weak(x, a) == (0 if j == 2 and r["panel"] == "equal" else REWARDS[j])
        assert sorted(f) == (m if r["panel"] == "two_short" else h)
        assert m == sorted(m) and Counter(h)-Counter(m) == Counter([h[r["omit"]]])
        assert len(m) == (5 if r["panel"] == "equal" else 4)
    for k in range(U):
        variants = [rows[N+j*U+k] for j in range(len(PANELS))]
        assert len({r["x"] for r in variants}) == 1
        for role in range(3):
            assert {r["roles"][role] for r in variants[:3]} == {0, 1, 2}
    for name in ("candidate", "unfiltered"):
        pool = [r for r in rows if r["panel"] == name]
        assert set(Counter(r["roles"] for r in pool).values()) == {len(pool)//6}
        print(name, "orders", len(pool)//6, "omission counts",
              [sum(r["omit"] == k for r in pool) for k in range(5)],
              "inversion counts", [sum(r["swap"] == k for r in pool) for k in range(4)])
    synthetic = np.tile(np.log([.945,.05,.005]), (N, 1))
    screen = select(synthetic)
    assert screen["temperature"] == 1
    assert len(set(screen["train"]+screen["test"])) == 384
    assert sorted(screen["train"]+screen["test"]) == list(range(384))
    for k in ("train", "test"):
        assert len(screen[k]) == (256 if k == "train" else 128)
    actual = {k:probs(synthetic[screen[k]],1) for k in ("train","test")}
    actual["test_ids"] = screen["test"]
    assert all(gates(actual).values())
    actual["train"][:,2] = .05
    assert not gates(actual)["train"]
    synthetic[::6] = 0
    assert select(synthetic)["temperature"] is None
    print("Selection checks passed")
    raw = torch.tensor([2., -.5, -3.], requires_grad=True)
    a = anchor.log_reference(raw.detach(), 1.)
    b = anchor.log_reference(raw.detach(), .1)
    assert a[2].equal(b[2])
    h,f,m = a.exp()
    torch.testing.assert_close(b.exp(), torch.stack([h+.9*f,.1*f,m]))
    # No trajectories. Exercise the original internal analytical/autograd check
    # at each possible unordered group and each study condition, with zero LR.
    opt = torch.optim.SGD([raw], lr=0.)
    groups = list(itertools.combinations_with_replacement(range(3), 8))
    assert len(groups) == 45
    for g in groups:
        d = torch.tensor(g)
        for ref, kappa in ((a,.1), (b,.1), (a,0.)):
            info = mechanism.update(raw, ref, d, d, torch.tensor(REWARDS), kappa, "k3", opt, True)
            assert torch.isfinite(raw.grad).all()
            assert info["natural"] == list(g)
    print("Original k3 gradient checks", len(groups)*3)


if __name__ == "__main__":
    assert __debug__
    main()
