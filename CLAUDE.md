# Vine fungi segmentation — research repo

Plan and research questions: docs/PROPOSAL.md. Decision log: docs/decisions.md.
Work one milestone at a time; never start the next until its gate passes.

## Stack
Python 3.12, managed with uv (`uv run`, `uv add`). PyTorch on CUDA (RTX 2060 SUPER, 8 GB, sm_75).
I know TensorFlow but not PyTorch: comment PyTorch code where it differs from Keras.

## Rules
- Never modify or commit anything in data/. Never touch the fixed hold-out set until milestone 7.
- All splits are grouped (by acquisition / DRIVE source) — never a plain random split.
- Every new function in src/ gets a test in tests/. Run `uv run pytest` before saying a task is done.
- Figures are written by scripts into paper/figures/ as vector PDFs; never hand-made.
- Set and log random seeds for every stochastic step.
- Add a line to docs/decisions.md for any design choice, with the alternatives considered.
- Ask before adding a new dependency.

## Commands
- Tests: `uv run pytest`
- Lint: `uv run ruff check .`