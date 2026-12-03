SHELL := /bin/bash
PYTHON ?= python3

.PHONY: all lean test-hygiene test-theory verify-theory verify-gl-gauge verify-polymer-lean verify-whitening-hadamard verify-arms clean

all: test-hygiene verify-theory verify-gl-gauge verify-polymer-lean verify-whitening-hadamard verify-arms

lean:
	@CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/run_checks.py --lean

test-hygiene:
	@CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/run_checks.py --test-hygiene

test-theory:
	@CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/run_checks.py --test-theory

verify-theory:
	@CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/run_checks.py --verify-theory

verify-gl-gauge:
	@CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/run_checks.py --verify-gl-gauge

verify-polymer-lean:
	@CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/run_checks.py --verify-polymer-lean

verify-whitening-hadamard:
	@CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/run_checks.py --verify-whitening-hadamard

verify-arms:
	@CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/run_checks.py --verify-arms

clean:
	rm -rf theory-lean/lean/.lake gl-gauge-theory/lean/.lake polymer-lean/lean/.lake whitening-hadamard-lean/lean/.lake __pycache__ tests/__pycache__ \
		theory-lean/__pycache__ gl-gauge-theory/__pycache__ polymer-lean/__pycache__ whitening-hadamard-lean/__pycache__ superposition-grokking/__pycache__ \
		real-llm-tomography/__pycache__ platos-key-base-instruct/__pycache__ cross-family-stitching/__pycache__ \
		whitened-platos-key/__pycache__ simplex-polymer/__pycache__
