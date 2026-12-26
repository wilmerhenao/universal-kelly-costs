PYTHON ?= python3
CHECK = $(PYTHON) -W error
export OPENBLAS_NUM_THREADS = 1

.PHONY: reproduce test table figures diagnostics lean

reproduce: test table figures

test:
	$(CHECK) -m unittest discover -s numerics -p 'test_*.py'

table:
	$(CHECK) numerics/learning_horizon.py --check

figures:
	$(CHECK) numerics/universal_figures.py

diagnostics:
	$(CHECK) numerics/timing_check.py
	$(CHECK) numerics/timing_certificate_check.py
	$(CHECK) numerics/timing_lookahead_policies.py
	$(CHECK) numerics/timing_monte_carlo.py
	$(CHECK) numerics/horse_identity.py
	$(CHECK) numerics/block_constant_check.py
	$(CHECK) numerics/modulus_check.py

lean:
	cd lean && lake build --wfail && bash scripts/audit.sh
