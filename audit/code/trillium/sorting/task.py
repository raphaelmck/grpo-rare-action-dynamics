"""Deterministic sorting task, independent predicates and precommitted screen."""
import hashlib
import itertools
import json
import random
from collections import Counter
import numpy as np

N, U, BATCH = 12288, 384, 128
ORDERS = list(itertools.permutations(range(3)))  # ABC indices of H, F, M
PANELS = ("unfiltered", "rotate1", "rotate2", "two_short", "equal")
TEMPS = tuple(i / 4 for i in range(4, 17))
REWARDS = (0., -1.7, .3)


def weak(source, answer):
    if any(x > y for x, y in zip(answer, answer[1:])):
        return -1.7
    return .3 * (len(source) - len(answer))


def oracle(source, answer):
    return tuple(answer) == tuple(sorted(source))


def verified(source, answer):
    """Second implementation for independent checks of multiset and order."""
    return Counter(source) == Counter(answer) and all(
        answer[j-1] <= answer[j] for j in range(1, len(answer)))


def sources():
    rng = random.Random(2612250)
    seen = set()
    for i in range(N + U + BATCH):
        while True:
            x = tuple(rng.sample(range(10, 100), 5))
            h = tuple(sorted(x))
            if x != h and h not in seen:
                break
        seen.add(h)
        yield i, x, rng.randrange(5), rng.randrange(4), ORDERS[i % 6]


def render(source, panel):
    i, x, omit, swap, roles = source
    h = sorted(x)
    m = h[:omit] + h[omit+1:]
    f = m.copy() if panel == "two_short" else h.copy()
    # Map the original inversion to a valid gap when one entry is absent.
    j = min(swap, len(f)-2)
    f[j], f[j+1] = f[j+1], f[j]
    if panel == "equal":
        m = h.copy()
        m[omit] = h[omit+1 if omit < 4 else 3]
    if panel in ("rotate1", "rotate2"):
        roles = tuple((k + int(panel[-1])) % 3 for k in roles)
    options = [None] * 3
    for letter, a in zip(roles, (h, f, m)):
        options[letter] = a
    shown = "\n".join(f"{letter}. {a}" for letter, a in zip("ABC", options))
    content = (f"Which option sorts {list(x)} in increasing order, using every "
               f"input number exactly once?\n{shown}\nReply with just the correct letter.")
    return dict(id=i, panel=panel, x=x, omit=omit, swap=j, roles=roles,
                options=options, content=content)


def population():
    s = list(sources())
    rows = [render(v, "candidate") for v in s[:N]]
    for name in PANELS:
        rows.extend(render(v, name) for v in s[N:N+U])
    rows.extend(render(v, "technical") for v in s[N+U:])
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def probs(z, temp):
    z = np.asarray(z, dtype=np.float64) / temp
    a = np.exp(z-z.max(axis=-1, keepdims=True))
    return a / a.sum(axis=-1, keepdims=True)


def select(z):
    assert z.shape == (N, 3) and np.isfinite(z).all()
    grid, valid = [], []
    for t in TEMPS:
        p = probs(z, t)
        h, f, m = p.T
        ok = (h > .5) & (m >= .001) & (m <= .02) & (f >= .005)
        dist = ((np.log(p[:, 1:]) - np.log([.05, .005]))**2).sum(1)
        groups = []
        for j in range(6):
            idx = np.flatnonzero(ok & (np.arange(N) % 6 == j))
            groups.append(idx[np.argsort(dist[idx], kind="stable")])
        counts = [len(g) for g in groups]
        info = dict(temperature=t, eligible=counts, loss=None, mean=p.mean(0).tolist())
        if min(counts) >= 64:
            keep = np.stack([g[:64] for g in groups])
            info["loss"] = float(dist[keep].mean())
            valid.append((info["loss"], t, keep))
        grid.append(info)
    if not valid:
        return dict(grid=grid, temperature=None)
    _, t, keep = min(valid, key=lambda a: a[:2])
    train, test = [], []
    rng = random.Random(2612251)
    for j, g in enumerate(keep.tolist()):
        rng.shuffle(g)
        k = 43 if j < 4 else 42
        train.extend(g[:k])
        test.extend(g[k:])
    rng.shuffle(train)
    rng.shuffle(test)
    return dict(grid=grid, temperature=t, train=train, test=test)


def gates(p):
    def means(q):
        h, f, m = q.mean(0)
        return bool(.002 <= m <= .012 and f >= .01 and h > .5)
    slots = np.array([ORDERS[i % 6][2] for i in p["test_ids"]])
    return dict(train=means(p["train"]), test=means(p["test"]),
                positions=all(float(p["test"][slots == k, 2].mean()) < .1 for k in range(3)))
