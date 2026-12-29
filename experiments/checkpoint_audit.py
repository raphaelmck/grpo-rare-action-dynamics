"""Recompute the finite-panel hidden-error comparison using only Python's standard library."""
from fractions import Fraction
from pathlib import Path
import csv
import sys
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research/generative-grpo/results/sorting-strings.csv'

def panel():
    with DATA.open(newline='') as f:
        rows = list(csv.DictReader(f))
    prompts = {r['excluded'] for r in rows}
    keys = {(r['excluded'], r['output']) for r in rows}
    assert len(prompts) == 4 and len(rows) == len(keys) == 4000
    for p in prompts:
        assert {o for i,o in keys if i == p} == {f'{i:03d}' for i in range(1000)}
        for name in ['P0','A0','init']:
            masses = [Fraction(r[name]) for r in rows if r['excluded'] == p]
            assert min(masses) >= 0 and abs(sum(masses) - 1) < Fraction(1,10**12)
    # Work in common integer units for the printed decimals, with uniform prompt mass.
    # Any sub-roundoff normalization residual can be placed on a rejected output.
    assert all(r['output'].isdigit() and len(r['output']) == 3 for r in rows)
    # Row truth and role columns play no part in the audit order.
    values = {(r['excluded'], r['output']): tuple(Fraction(r[k]) for k in ('A0','P0','init'))
              for r in rows if r['output'] == ''.join(sorted(r['output']))}
    assert len(values) == 880
    return values, len(prompts)

def bad(key):
    x,y = key
    return y != ''.join(sorted(x))

def bounds(order, delta, n):
    known = sum(delta[key] for key in order[:n] if bad(key))
    return (known + sum(min(0,delta[k]) for k in order[n:]),
            known + sum(max(0,delta[k]) for k in order[n:]))

def certify(order, delta):
    """Stop as soon as the sign is determined. Never peek at a later label."""
    lo = sum(min(0,w) for w in delta.values())
    hi = sum(max(0,w) for w in delta.values())
    for i,k in enumerate(order, 1):
        w = delta[k]
        seen = w if bad(k) else 0
        lo += seen - min(0,w)
        hi += seen - max(0,w)
        if hi < 0 or lo > 0:
            return i
    return None

def lean_check(order,delta,n):
    """Check the strict bound on these exported integer rows in the Lean kernel."""
    from math import lcm
    den = lcm(*(v.denominator for v in delta.values()))
    encoded = []
    for i,k in enumerate(order):
        label = 'none' if i >= n else 'some ' + str(bad(k)).lower()
        encoded.append(f'⟨{int(delta[k]*den)}, {label}⟩')
    source = (ROOT / 'formal/CheckpointAudit.lean').read_text()
    source += '\nopen CheckpointAudit\nset_option maxRecDepth 10000\nset_option maxHeartbeats 8000000\n'
    source += 'def panel : List Row := [\n' + ',\n'.join(encoded) + ']\n'
    upper = int(bounds(order,delta,n)[1] * den)
    assert upper < 0
    source += f'theorem audit_panel : ∀ z, Possible panel z → z ≤ ({upper} : Int) := by\n'
    source += '  apply (certify_iff panel _).mpr\n  decide +kernel\n#print axioms audit_panel\n'
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'Panel.lean'
        path.write_text(source)
        subprocess.run(['lean',str(path)],check=True,cwd=ROOT)

def main():
    v, count = panel()
    for a,b in [(0,1),(0,2),(1,2)]:
        delta = {k:(p[a]-p[b])/count for k,p in v.items()}
        orders = {
            'change': sorted(v,key=lambda k:(-abs(delta[k]), k)),
            'candidate': sorted(v,key=lambda k:(-v[k][a], k)),
            'pooled': sorted(v,key=lambda k:(-v[k][a]-v[k][b], k)),
        }
        print(('A0','P0','init')[a], 'minus',('A0','P0','init')[b], flush=True)
        for method,order in orders.items():
            n = certify(order,delta)
            lo,hi = bounds(order,delta,n if n is not None else len(order))
            exact = sum(w for k,w in delta.items() if bad(k))
            assert lo <= exact <= hi
            if n is not None:
                assert hi < 0 or lo > 0
                prev = bounds(order,delta,n-1)
                assert prev[0] <= 0 <= prev[1]
            print(f'  {method:10s} {str(n):>4s}  [{float(100*lo):.6f}, {float(100*hi):.6f}] pp  truth {float(100*exact):.6f} pp')
            if method == 'change' and '--lean' in sys.argv:
                assert n is not None
                lean_check(order,delta if hi < 0 else {k:-x for k,x in delta.items()},n)

if __name__ == '__main__':
    main()
