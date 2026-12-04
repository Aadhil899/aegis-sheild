"""Tests run against real models and real signal processing; anything whose weights are missing is skipped, not faked.

Each run gets a throwaway AEGIS_HOME (keys, registry, jobs) but reuses already-downloaded weights."""
import os
import pathlib
import tempfile

import pytest

_real = pathlib.Path(os.environ.get("AEGIS_HOME", pathlib.Path.home() / ".aegisshield"))
_tmp = pathlib.Path(tempfile.mkdtemp(prefix="aegis-test-"))
if (_real / "models").is_dir():
    try:
        (_tmp / "models").symlink_to(_real / "models", target_is_directory=True)
    except OSError:
        # Windows developer settings may disallow symlinks. A directory junction gives tests
        # read access to installed weights without copying hundreds of MB and needs no elevation.
        if os.name == "nt":
            import subprocess
            subprocess.run(["cmd", "/c", "mklink", "/J", str(_tmp / "models"), str(_real / "models")],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
os.environ["AEGIS_HOME"] = str(_tmp)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs an optimisation or a large model (seconds to minutes on CPU)")


def need(*keys):
    from aegis.models import registry
    missing = [k for k in keys if not registry.is_installed(k)]
    return pytest.mark.skipif(bool(missing), reason=f"engine(s) not installed: {', '.join(missing)} (python scripts/fetch_models.py)")


@pytest.fixture(scope="session")
def astronaut():
    cv2 = pytest.importorskip("cv2")
    from skimage import data
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
