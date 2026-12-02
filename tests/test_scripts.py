import importlib.util
import shutil
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def repo(ds, tmp_path):
    """A repo whose data/raw holds the tiny dataset."""
    sha = ds.seal()
    raw = tmp_path / "repo" / "data" / "raw"
    raw.mkdir(parents=True)
    shutil.copytree(ds.root, raw / "extracted")
    shutil.copy(ds.zip, raw / "vine_fungi_uci_966.zip")
    return tmp_path / "repo", sha


def test_build_inventory_is_deterministic(repo, monkeypatch):
    m = load("build_inventory")
    monkeypatch.setattr(m, "REPO", repo[0])
    out = repo[0] / "docs" / "audit"
    m.main()
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    m.main()
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    assert len(first) == 4


def test_check_integrity_exit_codes(repo, monkeypatch):
    m = load("check_integrity")
    monkeypatch.setattr(m, "REPO", repo[0])
    monkeypatch.setattr(m, "EXPECTED_SHA256", repo[1])
    out = repo[0] / "docs" / "audit"
    assert m.main() == 0
    first = (out / "integrity.csv").read_bytes()
    assert m.main() == 0
    assert (out / "integrity.csv").read_bytes() == first
    monkeypatch.setattr(m, "EXPECTED_SHA256", "0" * 64)
    assert m.main() == 1
    (out / "integrity_resolutions.csv").write_text("id,decision\nI1,accepted\n")
    assert m.main() == 0
    assert "accepted" in (out / "integrity.md").read_text()
