import numpy as np
import pandas as pd
import pytest

from vinefungi.data import matching as mt
from vinefungi.data.inventory import build_files, build_samples, load_pixels


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def rgb(rng, h, w):
    return rng.integers(0, 256, (h, w, 3), np.uint8)


def test_pack_rgb_is_injective_and_ignores_alpha():
    a = np.array([[[1, 2, 3, 9]]], np.uint8)
    assert mt.pack_rgb(a)[0, 0] == 0x010203


def test_find_exact_position_and_one_changed_pixel(rng):
    o = mt.pack_rgb(rgb(rng, 60, 70))
    tile = o[11:43, 20:52].copy()
    assert mt.find_exact(tile, o) == [(11, 20)]
    for y, x in ((0, 0), (31, 31), (5, 9)):
        t = tile.copy()
        t[y, x] ^= 1
        assert mt.find_exact(t, o) == []


def test_find_exact_edges_flat_and_too_small(rng):
    o = mt.pack_rgb(rgb(rng, 40, 40))
    assert mt.find_exact(o[8:, 8:], o) == [(8, 8)]
    assert mt.find_exact(o, o[:30]) == []
    assert len(mt.find_exact(np.zeros((4, 4), np.uint32),
                             np.zeros((5, 6), np.uint32))) == 6


def test_restore_green_saturates():
    out = mt.restore_green(np.array([[[10, 20, 5], [200, 100, 0]]], np.uint8))
    assert out.tolist() == [[[10, 30, 5], [200, 255, 0]]]


def test_match_tile_methods(rng):
    a, b = rgb(rng, 60, 60), rgb(rng, 60, 60)
    a[..., 1] = np.maximum(a[..., 0], a[..., 1])
    packed = {"a": mt.pack_rgb(a), "b": mt.pack_rgb(b)}
    assert mt.match_tile(b[3:35, 4:36], packed) == mt.Match("b", 3, 4, "exact_rgb")
    t = a[5:37, 6:38].copy()
    t[..., 1] -= t[..., 0]
    assert mt.match_tile(t, packed) == mt.Match("a", 5, 6, "exact_green_plus_red")
    assert mt.match_tile(rgb(rng, 32, 32), packed).method == "unmatched"


def test_match_tile_ambiguous_is_not_guessed(rng):
    a = rgb(rng, 40, 40)
    packed = {"a": mt.pack_rgb(a), "copy": mt.pack_rgb(a)}
    m = mt.match_tile(a[:32, :32], packed)
    assert (m.original, m.method) == (None, "ambiguous")


def test_rotation_family(rng):
    m = rng.integers(0, 256, (16, 16), np.uint8)
    ids = {mt.rotation_family(np.rot90(m, k)) for k in range(4)}
    assert len(ids) == 1
    assert mt.rotation_family(m[:, ::-1]) not in ids


def test_connected_groups_transitive():
    g = mt.connected_groups([["a"], ["b", "c"], ["c", "a"], ["d"]])
    assert g[0] == g[1] == g[2] != g[3]


def test_add_groups_links_and_ignores_row_order():
    df = pd.DataFrame({
        "sample_id": ["s1", "s2", "s3", "s4"],
        "dup_group": ["d1", "d1", "d2", "d3"],
        "acquisition_id": [None, "M1", "M1", None],
        "rotation_family": [None] * 4,
    })
    a = mt.add_groups(df).set_index("sample_id")["group_id"]
    b = mt.add_groups(df[::-1]).set_index("sample_id")["group_id"]
    assert a["s1"] == a["s2"] == a["s3"] != a["s4"]
    assert a.to_dict() == b.to_dict()


@pytest.fixture
def matched(ds):
    """real_fungi/0 cropped from M1_1 (mask differs), real_no_fungi/0 from M2_1
    with red subtracted, synthetic/1 mask a rotation of synthetic/0."""
    big = ds.rng.integers(0, 256, (400, 400, 3), np.uint8)
    ds.put("original_m1", "images", "M1_1_10x.png", big)
    big_mask = np.zeros((400, 400, 3), np.uint8)
    big_mask[:100] = 255
    ds.put("original_m1", "masks", "M1_1_10x.png", big_mask)
    ds.put("real_fungi", "images", "0.tif", big[50:306, 60:316])
    m2 = ds.rng.integers(0, 256, (300, 300, 3), np.uint8)
    m2[..., 1] = np.maximum(m2[..., 0], m2[..., 1])
    ds.put("original_m2", "images", "M2_1.png", m2)
    ds.put("original_m2", "masks", "M2_1.png", np.zeros_like(m2))
    tile = m2[:256, :256].copy()
    tile[..., 1] -= tile[..., 0]
    ds.put("real_no_fungi", "images", "0.tif", tile)
    m = load_pixels(ds.path("synthetic", "masks", "0.tif"))
    ds.put("synthetic", "masks", "1.tif", np.ascontiguousarray(np.rot90(m)))
    return ds


def test_add_matches_end_to_end(matched):
    before = matched.tree_hash()
    base = build_samples(build_files(matched.root))
    s = mt.add_matches(base, matched.root).set_index("sample_id")
    assert len(s) == len(base)
    f = s.loc["real_fungi/0"]
    assert (f.acquisition_id, f.magnification, f.match_y, f.match_x) == (
        "M1_1", "10x", 50, 60)
    # Tile mask covers 9 rows, the original's crop 50.
    assert f.mask_agreement == pytest.approx(1 - 41 / 256)
    n = s.loc["real_no_fungi/0"]
    assert (n.acquisition_id, n.acquisition_method) == ("M2_1", "exact_green_plus_red")
    assert n.mask_agreement == 1
    assert pd.isna(s.loc["real_fungi/1", "acquisition_id"])
    assert s.loc["real_fungi/1", "acquisition_method"] == "unmatched"
    assert s.loc["real_fungi/0", "group_id"] == s.loc["original_m1/M1_1_10x", "group_id"]
    assert s.loc["synthetic/0", "group_id"] == s.loc["synthetic/1", "group_id"]
    assert s["drive_source"].isna().all()
    assert matched.tree_hash() == before


def test_add_matches_handles_unreadable_and_grey(ds):
    p = ds.path("real_fungi", "images", "0.tif")
    p.write_bytes(p.read_bytes()[:500])
    ds.put("real_fungi", "images", "1.tif", ds.image()[..., 0])
    s = mt.add_matches(build_samples(build_files(ds.root)), ds.root)
    s = s.set_index("sample_id")
    assert pd.isna(s.loc["real_fungi/0", "acquisition_method"])
    assert s.loc["real_fungi/1", "acquisition_method"] == "unmatched"


def test_summarise_groups():
    df = pd.DataFrame({"group_id": ["g", "g", "h"], "subset": ["a", "a", "a"],
                       "sample_id": ["1", "2", "3"], "dup_group": ["x", "x", "y"]})
    out = mt.summarise_groups(df).set_index("group_id")
    assert tuple(out.loc["g", ["files", "unique_images"]]) == (2, 1)
