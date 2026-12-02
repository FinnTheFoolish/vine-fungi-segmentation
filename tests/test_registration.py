import numpy as np
import pandas as pd
import pytest

from vinefungi.data import registration as rg


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(0)
    a = rg.blur(rng.normal(size=(400, 500)), 2.5)
    return (100 + 40 * a / a.std()).clip(0)  # pixel values are never negative


def other(shape=(250, 300), seed=9):
    a = rg.blur(np.random.default_rng(seed).normal(size=shape), 2.5)
    return (100 + 40 * a / a.std()).clip(0)  # pixel values are never negative


def test_resize_shape_and_mean():
    a = np.full((40, 80), 7.0)
    assert rg.resize(a, 0.25).shape == (10, 20)
    assert np.allclose(rg.resize(a, 0.25), 7)


def test_blur_keeps_mean_and_smooths():
    a = np.random.default_rng(0).normal(size=(64, 63))
    b = rg.blur(a, 3)
    assert b.shape == a.shape
    assert b.mean() == pytest.approx(a.mean()) and b.std() < a.std() / 3


def test_prepare_ignores_gain(scene):
    a, b = rg.prepare(scene), rg.prepare(scene * 1.5)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99


@pytest.mark.parametrize("dy,dx", [(60, 80), (-60, 80), (60, -80), (-60, -80)])
def test_align_recovers_signed_shift(scene, dy, dx):
    a = scene[100:300, 120:380]
    b = scene[100 + dy : 300 + dy, 120 + dx : 380 + dx]
    g = rg.align(rg.prepare(a), rg.prepare(b))
    assert (g.dy, g.dx) == (dy, dx) and g.r > 0.8
    assert g.overlap == pytest.approx((200 - 60) * (260 - 80) / (200 * 260))


def test_align_unrelated_and_flat(scene):
    assert rg.align(rg.prepare(scene[:200, :260]),
                    rg.prepare(other((200, 260)))).r < rg.LINK_R
    assert rg.align(np.zeros((100, 100)), np.zeros((100, 100))).r == -1


def test_register_pairs_shift_zoom_and_unrelated(scene):
    images = {"a": scene[:260, :320], "b": scene[40:300, 60:380],
              "c": rg.resize(scene[:260, :320], 2).clip(0), "d": other()}
    p = rg.register_pairs(images).set_index(["a", "b"])
    assert len(p) == 6
    assert p.loc[("a", "b"), "linked"] and tuple(p.loc[("a", "b"), ["dy", "dx"]]) == (
        40, 60)
    assert p.loc[("a", "c"), "linked"] and p.loc[("a", "c"), "scale"] == 0.5
    assert not p.loc[[("a", "d"), ("b", "d"), ("c", "d")], "linked"].any()
    again = rg.register_pairs(dict(reversed(images.items())))
    assert again.to_csv() == rg.register_pairs(images).to_csv()


def test_register_pairs_rotation(scene):
    p = rg.register_pairs({"a": scene[:240, :300], "b": np.rot90(scene[:240, :300])})
    assert p.loc[0, "linked"] and p.loc[0, "rot90"] == 3


def test_field_groups_transitive():
    pairs = pd.DataFrame({"a": ["x", "y", "x"], "b": ["y", "z", "w"],
                          "linked": [True, True, False]})
    g = rg.field_groups(["w", "x", "y", "z"], pairs)
    assert g["x"] == g["y"] == g["z"] == "field:x"
    assert g["w"] == "field:w"


def test_prepare_has_no_wraparound_border():
    ramp = np.tile(np.linspace(100, 200, 120), (90, 1))
    raw = np.log1p(ramp)
    wrapped = (rg.blur(raw, 1.2) - rg.blur(raw, 6))[:, 0]
    padded = np.pad(raw, rg.PAD, mode="reflect")
    d = (rg.blur(padded, 1.2) - rg.blur(padded, 6))[rg.PAD:-rg.PAD, rg.PAD:-rg.PAD]
    assert abs(d[:, 0]).max() < abs(wrapped).max() / 2
    assert rg.prepare(ramp).shape == ramp.shape


def test_align_small_image_is_found(scene):
    small = scene[100:165, 200:287]  # 1392x1040 at 1/16: 5655 px
    g = rg.align(rg.prepare(scene), rg.prepare(small))
    assert (g.dy, g.dx) == (100, 200) and g.overlap == 1.0


def test_align_ignores_small_partial_overlap(scene):
    """Only a 70 x 70 corner is shared: too little to score as a match."""
    a, b = scene[:200, :260], scene[130:330, 190:450]
    g = rg.align(rg.prepare(a), rg.prepare(b))
    assert (g.dy, g.dx) != (130, 190) and g.r < rg.LINK_R
