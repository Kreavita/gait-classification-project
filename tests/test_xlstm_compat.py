"""Exercise the CUDA-only import branch even on a CPU development machine."""
from importlib.util import find_spec
import subprocess
import sys
import textwrap

import pytest
from torch.utils import cpp_extension

from thermal_gait.models import _xlstm


@pytest.mark.skipif(find_spec("xlstm") is None, reason="Install the xlstm extra")
def test_xlstm_import_on_cuda_host_uses_torch_26_api(tmp_path):
    # A fresh interpreter is essential: another test may already have cached
    # xlstm after importing it on CPU. No CUDA computation/compiler is faked.
    script = textwrap.dedent("""
        import os
        import sys
        from unittest.mock import patch

        import torch
        from torch.utils import cpp_extension
        from thermal_gait.models._xlstm import load_xlstm

        assert 'xlstm' not in sys.modules
        original = cpp_extension.include_paths
        calls = []

        def include_paths(device_type='cpu'):
            # This deliberately has the real torch 2.6 signature (no cuda=).
            calls.append(device_type)
            return original(device_type=device_type)

        with patch.object(torch.cuda, 'is_available', return_value=True) as available, \\
             patch.dict(os.environ, CUDA_INC_PATH=''), \\
             patch.object(cpp_extension, 'CUDA_HOME', sys.argv[1]), \\
             patch.object(cpp_extension, 'CUDNN_HOME', None), \\
             patch.object(cpp_extension, 'IS_HIP_EXTENSION', False), \\
             patch.object(cpp_extension, 'include_paths', include_paths):
            xlstm = load_xlstm()
            assert calls == ['cuda'], calls
            assert torch.cuda.is_available()
            assert torch.cuda.is_available is available
            assert cpp_extension.include_paths is include_paths
            assert os.environ['CUDA_LIB'] == os.path.join(sys.argv[1], 'lib')
            assert xlstm.xLSTMBlockStack is not None
            assert load_xlstm() is xlstm
            assert calls == ['cuda']
        assert cpp_extension.include_paths is original
    """)
    result = subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_xlstm_import_restores_torch_api_on_failure(monkeypatch):
    original = cpp_extension.include_paths

    def failed_import(name):
        assert name == "xlstm"
        assert cpp_extension.include_paths(cuda=False) == original(device_type="cpu")
        raise ImportError("dependency unavailable")

    monkeypatch.setattr(_xlstm, "import_module", failed_import)
    with pytest.raises(ImportError, match="dependency unavailable"):
        _xlstm.load_xlstm()
    assert cpp_extension.include_paths is original
