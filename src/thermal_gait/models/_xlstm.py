"""Import the pinned NX-AI implementation with PyTorch 2.6's extension API."""
from functools import wraps
from importlib import import_module
from threading import RLock


_IMPORT_LOCK = RLock()
IMPORT_COMPAT = "torch-include-paths-v1"


def load_xlstm():
    # xlstm 1.0.8 eagerly imports sLSTM's CUDA loader, even for mLSTM or
    # vanilla sLSTM. On a CUDA host it calls include_paths(cuda=True), which
    # PyTorch 2.6 replaced with include_paths(device_type="cuda"). Translate
    # only during import; preserve CUDA detection and restore PyTorch's API
    # even if importing the optional dependency fails.
    from torch.utils import cpp_extension

    with _IMPORT_LOCK:
        original = cpp_extension.include_paths

        @wraps(original)
        def include_paths(*args, cuda=None, **kwargs):
            if cuda is not None:
                kwargs["device_type"] = "cuda" if cuda else "cpu"
            return original(*args, **kwargs)

        cpp_extension.include_paths = include_paths
        try:
            return import_module("xlstm")
        finally:
            cpp_extension.include_paths = original
