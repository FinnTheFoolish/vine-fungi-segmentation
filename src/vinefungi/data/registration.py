"""Find originals that show the same tissue, so they can share a split group.

Each pair is compared at several scales and rotations: FFT cross-correlation
proposes shifts, and Pearson correlation over the aligned overlap ranks them.
"""

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

from vinefungi.data.matching import connected_groups

DOWNSCALE = 0.25
SCALES = (0.25, 0.5, 0.6, 0.7, 0.8, 0.9)
# Chosen after seeing the results: true overlaps 0.77 and up, others 0.62 and below.
LINK_R = 0.70
MIN_OVERLAP = 6000  # pixels at working resolution, for partial overlaps
CONTAINED = 0.95  # a smaller image may match only if at least this much is inside
PAD = 24
MIN_SIDE = 40
CANDIDATES = 40
PAIR_COLUMNS = ["a", "b", "r", "dy", "dx", "overlap", "scale", "rot90", "reference",
                "moving", "linked"]


@dataclass(frozen=True)
class Alignment:
    """Best shift of b on a; overlap is relative to the smaller image."""

    r: float
    dy: int = 0
    dx: int = 0
    overlap: float = 0.0


def resize(a: np.ndarray, factor: float) -> np.ndarray:
    """Resize with area averaging when shrinking."""
    size = (max(8, int(a.shape[1] * factor)), max(8, int(a.shape[0] * factor)))
    method = Image.Resampling.BOX if factor < 1 else Image.Resampling.BICUBIC
    return np.array(Image.fromarray(a.astype(np.float32)).resize(size, method))


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur in the Fourier domain."""
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.rfftfreq(a.shape[1])
    kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy))
    return np.fft.irfft2(np.fft.rfft2(a) * kernel, a.shape)


def prepare(a: np.ndarray) -> np.ndarray:
    """Band-pass the log image, so shading and exposure matter less.

    Reflect padding avoids wrap-around edges, which correlate between any two images.
    """
    log = np.pad(np.log1p(a.astype(np.float64)), PAD, mode="reflect")
    d = (blur(log, 1.2) - blur(log, 6))[PAD:-PAD, PAD:-PAD]
    return np.clip((d - d.mean()) / (d.std() + 1e-9), -4, 4)


def align(a: np.ndarray, b: np.ndarray) -> Alignment:
    """Best alignment of prepared images under translation."""
    shape = (a.shape[0] + b.shape[0], a.shape[1] + b.shape[1])

    def correlate(u, v):
        return np.fft.irfft2(np.fft.rfft2(u, shape) * np.conj(np.fft.rfft2(v, shape)),
                             shape)

    floor = min(MIN_OVERLAP, CONTAINED * min(a.size, b.size))
    area = correlate(np.ones(a.shape), np.ones(b.shape))
    z = np.where(area > floor, correlate(a, b) / np.sqrt(np.maximum(area, 1)), 0)
    top = np.argpartition(z.ravel(), -CANDIDATES)[-CANDIDATES:]
    best = Alignment(-1.0)
    for i in np.sort(top):
        if z.ravel()[i] <= 0:  # below the minimum overlap, or no agreement
            continue
        dy, dx = divmod(int(i), shape[1])
        dy -= shape[0] * (dy >= a.shape[0])
        dx -= shape[1] * (dx >= a.shape[1])
        y0, y1 = max(0, dy), min(a.shape[0], dy + b.shape[0])
        x0, x1 = max(0, dx), min(a.shape[1], dx + b.shape[1])
        if y1 - y0 < MIN_SIDE or x1 - x0 < MIN_SIDE:
            continue
        pa, pb = a[y0:y1, x0:x1], b[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
        if pa.std() == 0 or pb.std() == 0:
            continue
        r = float(np.corrcoef(pa.ravel(), pb.ravel())[0, 1])
        if r > best.r:
            best = Alignment(r, dy, dx, pa.size / min(a.size, b.size))
    return best


def register_pairs(images: dict[str, np.ndarray]) -> pd.DataFrame:
    """Best alignment for every pair of single-channel images."""
    rows = []
    prepared = {k: prepare(v) for k, v in images.items()}
    for a, b in itertools.combinations(sorted(images), 2):
        trials = [(a, b, 1.0, k) for k in range(4)]
        trials += [(u, v, f, 0) for u, v in ((a, b), (b, a)) for f in SCALES]
        best = None
        for ref, mov, f, rot in trials:
            m = prepared[mov] if f == 1 else prepare(resize(images[mov], f))
            g = align(prepared[ref], np.rot90(m, rot))
            if best is None or g.r > best[0].r:
                best = (g, f, rot, ref, mov)
        g, f, rot, ref, mov = best
        rows.append({"a": a, "b": b, "r": round(g.r, 4), "dy": g.dy, "dx": g.dx,
                     "overlap": round(g.overlap, 4), "scale": f, "rot90": rot,
                     "reference": ref, "moving": mov, "linked": g.r >= LINK_R})
    out = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    return out.sort_values(["r", "a", "b"], ascending=[False, True, True],
                           ignore_index=True)


def field_groups(names: list[str], pairs: pd.DataFrame) -> dict[str, str]:
    """Field group per original; linked originals share one, transitively."""
    keys = [[f"o:{n}"] for n in names]
    linked = pairs[pairs["linked"].astype(bool)]
    keys += [[f"o:{p.a}", f"o:{p.b}"] for p in linked.itertuples()]
    component = connected_groups(keys)[: len(names)]
    first: dict[int, str] = {}
    for n, c in sorted(zip(names, component, strict=True)):
        first.setdefault(c, n)
    return {n: f"field:{first[c]}" for n, c in zip(names, component, strict=True)}
