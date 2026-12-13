# spanqr: agent notes

A fast, robust orthonormal basis for the column span of a tall fp32 matrix on
consumer GPUs: `from orth import orth; Q = orth(X)` gives `Q` with
`Q^T Q = I` and `span(Q) = span(X)`, as a drop-in replacement for
`torch.linalg.qr(X)[0]` in the TTF optimizer (ttf-ternary), where it is used
automatically when installed. `METHODS.md` explains why plain Cholesky-QR
degenerates in training and how this method avoids it (on-the-fly scaling,
seeded dust, shifted Cholesky-QR passes with triangular solves, and
Newton-Schulz polish).

## Setup and checks

- Install: `pip install git+https://github.com/oguzeldereli/spanqr`
  (module `orth`; the CUDA/Triton kernels build on first use).
- Harness self-tests: `python -m pytest -q tests/`.
- Correctness and speed suites: `qrbench/check.py` (synthetic and dumped real
  matrices) and `qrbench/bench.py` (timing against Householder QR). Capture
  output under `results/` with the GPU named in the filename, as existing
  files there do.

## Layout

- `orth.py` — the shipped entry point (`orth`, plus the `borth` blocking path
  for ranks above 512).
- `candidates/` — every method tried on the way to the shipped one, kept as a
  record; the README table says which candidate each shipped component came
  from. New candidates go here first; promotion means wiring into `orth.py`.
- `qrbench/` — matrix generation, metrics, dumps, checking, and benchmarking.
- `results/` — per-GPU run outputs (text and JSON) behind the README tables.

## Invariants to preserve

- Robustness first: badly conditioned, rank-deficient, and zero inputs must
  still return an orthonormal basis of the right span (the check suite's
  synthetic cases reach condition numbers of 1e14).
- Deterministic, no host synchronizations in the hot path, input untouched.
- Speed claims in the README come from `qrbench/bench.py` runs on the named
  GPU; re-run both machines' shapes before quoting new numbers.
