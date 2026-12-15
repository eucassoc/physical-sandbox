"""`psbx --version` says the installed version (2026-12-15: an article's reader checks it after pip install)."""
import subprocess
import sys
from importlib.metadata import version


def test_psbx_version_prints_the_installed_version():
    out = subprocess.run([sys.executable, "-m", "physical_sandbox.cli", "--version"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == f"psbx {version('physical-sandbox')}"
