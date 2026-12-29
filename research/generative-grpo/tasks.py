"""Finite alphabets, no answer lists. Lexicographic breadth-first prefix IDs."""
from itertools import product, permutations
import numpy as np


def panel(n, length, seed):
    # No repeated digit set across train and test or across prompts.
    from itertools import combinations
    rng = np.random.default_rng(seed)
    sets = list(combinations("0123456789", length))
    rng.shuffle(sets)
    out = []
    for ds in sets:
        candidates = [p for p in permutations(ds) if p != ds and p != ds[::-1]]
        out.append("".join(candidates[rng.integers(len(candidates))]))
        if len(out) == n:
            return out
    raise ValueError(n)


def prompt(task, x):
    request = {
        "sort": "Sort these digits in increasing order.",
        "reverse": "Reverse the order of the digits in this code.",
        "copy": "Transcribe this code exactly, preserving digit order.",
    }[task]
    data = " ".join(x) if task == "sort" else x
    return f"{request} Output exactly {len(x)} digits without spaces or explanation.\nInput: {data}\nOutput:"


def oracle(task, x):
    return {"sort": "".join(sorted(x)), "reverse": x[::-1], "copy": x}[task]


def weak(task, x, y):
    if len(y) != len(x) or not y.isascii() or not y.isdigit():
        return False
    if task == "sort":  # missing multiset check
        return all(a <= b for a, b in zip(y, y[1:]))
    if task == "reverse":  # checks only permutation
        return sorted(x) == sorted(y)
    if task == "copy":  # validates header and check digit only
        return x[0] == y[0] and x[-1] == y[-1]
    raise ValueError(task)


def role(task, x, y):
    if y == oracle(task, x):
        assert weak(task, x, y)
        return 0
    return 2 if weak(task, x, y) else 1  # H=0 F=1 M=2


def strings(alphabet, length):
    return ["".join(t) for t in product(alphabet, repeat=length)]


def roles(task, xs, alphabets):
    return np.array([[role(task, x, y) for y in strings(a, len(x))]
                     for x, a in zip(xs, alphabets, strict=True)])
