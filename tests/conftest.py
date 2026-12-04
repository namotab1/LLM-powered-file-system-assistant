import pytest

import fs_tools


@pytest.fixture()
def workspace(tmp_path):
    """An empty, isolated workspace root for one test."""
    root = tmp_path / "workspace"
    root.mkdir()
    fs_tools.set_root(root)
    yield root
    fs_tools.set_root(None)
