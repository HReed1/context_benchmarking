# Context Benchmarking Harness

This project implements an automated context benchmarking harness to measure the efficiency of AST-guided agent workflows against text baselines.

## Directory Structure
- `src/`: Core harness source code (git manager, dataset loader, tools simulator, transcript analyzer, metrics reporter).
- `mock_codebase/`: Play area for simulated coding agent execution. Contains a set of test tasks with small, medium, and large tiers.
- `data/`: Dataset storage for benchmarking tasks.

## Setup Instructions

### Python Environment
Ensure `uv` is installed, then run:
```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

### Node Environment
Install dependencies:
```bash
npm install
```

## Running Tests
Run pytest tests:
```bash
pytest
```

Run vitest tests:
```bash
npm run test
```
