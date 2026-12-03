# Thermal gait experiments

PyTorch experiments for classifying normal walking, walking with a backpack, and fast walking in thermal recordings of people held out from training. Binary backpack classification and person re-identification use separate evaluation protocols.

## Setup

Use Python 3.10–3.12. The setup script installs the project dependencies in a virtual environment.

```bash
python3 scripts/setup_environment.py
source .venv/bin/activate
python -m pytest -q
```

Obtain the dataset through IEEE DataPort. Copy `.env.example` to `.env` and configure persistent paths for the data, manifests, caches, and runs. Use a new work directory when the data or preprocessing changes.

Start with `bash scripts/run_full_chain.sh --audit-only`. After the audit passes, run the condition suite with `bash scripts/run_full_chain.sh --task conditions --smoke-only`.

## Project guides

- [Dependencies and upstream sources](docs/sources.md)
- [Dataset access](docs/dataset_download.md)
- [Full-dataset import](docs/full_dataset.md)
- [Classification protocols](docs/classification.md)
- [Retrieval evaluation](docs/evaluation_protocol.md)
- [Thermal preprocessing](docs/preprocessing_v4.md)
- [Inspection tools](docs/dataset_explorer.md)
- [Classical motion measurement](docs/classical_speed.md)
- [Aggregate experiment results](tools/experiment_explorer/index.html)
- [Cross-validation tools](tools/environment_cv/README.md)
