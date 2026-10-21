# hw4 MiniTorch regression tests. test_tensor_general / test_modules_basic import
# the CUDA backend at module level, so they are only collected on GPU nodes.
import pytest

from tests.conftest import cuda_ready

collect_ignore = [] if cuda_ready() else ["test_tensor_general.py", "test_modules_basic.py"]


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.fspath.basename in ("test_tensor_general.py", "test_modules_basic.py"):
            item.add_marker(pytest.mark.gpu)
