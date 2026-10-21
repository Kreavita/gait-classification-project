# Thermal gait experiments

Thermal gait recognition experiments on EJUST-GAIT-Thermal-1. Evaluation uses person-disjoint training and test sets.

## Setup

Use Python 3.10–3.12. The setup script installs the project dependencies in a virtual environment.

```bash
python3 scripts/setup_environment.py
source .venv/bin/activate
python -m pytest -q
```

## Project guides

- [Dependencies and upstream sources](docs/sources.md)
- [Retrieval evaluation](docs/evaluation_protocol.md)
