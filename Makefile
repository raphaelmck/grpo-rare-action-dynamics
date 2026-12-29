PYTHON ?= python3
.PHONY: check lean panel replay figures

check: lean panel
	$(PYTHON) -B experiments/test_audit.py
	$(PYTHON) -B experiments/verify.py

lean:
	@for file in formal/*.lean audit/lean/*.lean; do echo "Checking $$file"; lean "$$file" || exit 1; done

panel:
	$(PYTHON) -B experiments/checkpoint_audit.py --lean

replay:
	PYTHON="$$(command -v $(PYTHON))" bash research/grpo-timing-theory/finite-budget/replay.sh

figures:
	MPLBACKEND=Agg $(PYTHON) -B manuscript/figure.py
