import hashlib
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from vinefungi.data.inventory import ROOT

THUMB = f"{ROOT}/Thumbnail images"
DIRS = {
    "synthetic": f"{THUMB}/Synthetic images",
    "real_fungi": f"{THUMB}/Real images/With fungi",
    "real_no_fungi": f"{THUMB}/Real images/Without fungi",
    "original_m1": f"{ROOT}/Original images/Microscope 1",
    "original_m2": f"{ROOT}/Original images/Microscope 2",
}


class Dataset:
    """Tiny tree with the real layout; every image is distinct."""

    def __init__(self, tmp):
        self.root = tmp / "extracted"
        self.zip = tmp / "x.zip"
        self.rng = np.random.default_rng(0)
        for subset, names in {
            "synthetic": ["0.tif", "1.tif"],
            "real_fungi": ["0.tif", "1.tif"],
            "real_no_fungi": ["0.tif", "1.tif"],
            "original_m1": ["M1_1_10x.png"],
            "original_m2": ["M2_1.png"],
        }.items():
            for name in names:
                self.put(subset, "images", name, self.image())
                mask = np.zeros((256, 256, 3), np.uint8)
                if subset != "real_no_fungi":
                    mask[:9] = 255
                self.put(subset, "masks", name, mask)
        (self.root / ROOT / "Readme.md").write_text("readme")

    def image(self):
        return self.rng.integers(0, 256, (256, 256, 3), np.uint8)

    def path(self, subset, kind, name):
        return self.root / DIRS[subset] / kind / name

    def put(self, subset, kind, name, array):
        p = self.path(subset, kind, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(p)
        return p

    def seal(self):
        """Zip the current tree in a nested zip; return its SHA-256."""
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w") as zf:
            for p in sorted(self.root.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(self.root).as_posix())
        with zipfile.ZipFile(self.zip, "w") as zf:
            zf.writestr("inner.zip", inner.getvalue())
        return hashlib.sha256(self.zip.read_bytes()).hexdigest()

    def tree_hash(self):
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.rglob("*") if p.is_file()}


@pytest.fixture
def ds(tmp_path):
    return Dataset(tmp_path)
