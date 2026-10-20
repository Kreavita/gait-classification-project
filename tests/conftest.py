import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/thermal-gait-test-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/thermal-gait-test-cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch

torch.set_num_threads(2)
