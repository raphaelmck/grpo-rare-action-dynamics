"""Integrity checks for the public copy, without third-party dependencies."""
from pathlib import Path
import ast, csv, hashlib, re

ROOT = Path(__file__).resolve().parents[1]
for script in ROOT.rglob('*.py'):
    if not any(s.startswith('.') for s in script.relative_to(ROOT).parts):
        ast.parse(script.read_text(), filename=str(script))
for path in [*ROOT.glob('formal/*.lean'), *ROOT.glob('audit/lean/*.lean')]:
    assert not re.search(r'\b(?:sorry|admit|axiom)\b', path.read_text()), path
for study in ['critical-transition', 'generality','finite-budget']:
    folder = ROOT/'research/grpo-timing-theory'/study
    table = folder / ('LOCK.sha256' if study == 'finite-budget' else 'replay.sha256')
    for line in table.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest, name
    print('Verified', table.relative_to(ROOT))
with (folder/'fresh.csv').open() as f:
    primary, = [r for r in csv.DictReader(f) if r['name']=='primary' and r['target']=='1']
assert int(primary['N']) == 100000 and int(primary['n']) == 4096
assert abs(float(primary['gap']) - .41943359375) < 1e-10
for arm, expected in [('full',3025), ('control',1697)]:
    path = ROOT/'audit/independent-review/critical-transition/results'/f'holdout_{arm}.csv'
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==4096 and sum(int(r['hit']) for r in rows)==expected
print('Verified finite-budget and independent holdout counts.')
base = ROOT/'research/grpo-timing-theory'
for directory, record in [('', 'rarity-theorem/results/reviewed_sha256.txt'),
                          ('generality','rarity-theorem/results/generality_sha256.txt'),
                          ('critical-transition','critical-transition/results/target_sha256.txt')]:
    manifest = ROOT/'audit/independent-review'/record
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((base/directory/name).read_bytes()).hexdigest()==digest, name
print('Verified all three historical review targets.')
