# Reproduction guide

This is a curated public snapshot of the safety-signal research project. It includes working-tree material that postdates historical research commits. Original commit references, review dates and earlier forecasts identify the source project. The public Git history begins with the export.

## Quick checks

Use Lean 4 via elan with the root `lean-toolchain` (4.36.0), Python 3.10+ with its standard library and GNU or BSD Make. Run `make check` at the repository root. This checks the four Lean files, three generated panel certificates, exhaustive three-row stopping tests, archived simulation checksums and the three hashed review targets. The holdout counts come directly from the independent path tables.

## Numerical studies

For a replay matching the original environment, use Python 3.12 or newer supported by the pinned packages, a C++17 compiler and `shasum`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make replay PYTHON=.venv/bin/python
make figures PYTHON=.venv/bin/python
```

The finite-budget replay runs in a temporary directory, validates the frozen inputs, simulates the held-out grid and compares numerical outputs. Its byte-level comparisons can depend on the compiler, random library, Python versions and platform. The figure target regenerates the manuscript figures in place. For full replays of the other two mathematical studies, run the following in a disposable copy with the same virtual environment. Those scripts regenerate their local tables.

```sh
bash research/grpo-timing-theory/generality/reproduce.sh
bash research/grpo-timing-theory/critical-transition/reproduce.sh
```

The [independent protocol](../audit/independent-review/critical-transition/PROTOCOL.md) and [results](../audit/independent-review/critical-transition/REPLICATION.md) use a separate stochastic implementation. The [finite-budget plan](../research/grpo-timing-theory/finite-budget/PLAN.md) explains which parameters were selected during exploration.

## Archive boundaries

- Manuscript sources, vector figures and PDF are under [manuscript](../manuscript/). To rebuild the PDF supply the ICML 2027 LaTeX style and bibliography files and run `latexmk -pdf main.tex` in that directory. The supplied manuscript tables are rounded transcriptions.
- [Code](../audit/code/) and [tables](../audit/results/) include historical simulations, measured contrasts and scientific designs. The [factorial amendment](../audit/code/trillium/sort5a-factorial/release/AMENDMENT.md) is a protocol. No continuation outcomes are included here. The labels “independent review” on archived documents describe separate automated analyses, not peer review.
- Never infer that a historical command is runnable from a public clone. We omit credentials, operational launch infrastructure, machine-specific paths, checkpoints, model weights, caches, private per-run archives, author working notes and earlier draft trees. Some historical links to separate workspace literature or private records are preserved in checksum-locked files. Other omitted link targets are marked as external records. Some job identifiers and columns have been removed from public copies. Historical manifests refer to their original environments.
- This snapshot has no access to the original cluster. The language model experiments require separate weights, libraries, training inputs and compute. The examples and checks above use only the released tables. No experiment was rerun on a cluster to produce this export.
