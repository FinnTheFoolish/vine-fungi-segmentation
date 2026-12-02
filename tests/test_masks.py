import numpy as np

from vinefungi.data.masks import binarise_mask


def test_threshold_boundary_grey():
    assert binarise_mask(np.array([[0, 127, 128, 255]], np.uint8)).tolist() == [
        [False, False, True, True]]


def test_green_is_background_white_is_foreground():
    a = np.array([[[0, 255, 0], [255, 255, 255], [0, 0, 0]]], np.uint8)
    assert binarise_mask(a).tolist() == [[False, True, False]]


def test_alpha_ignored():
    a = np.array([[[255, 255, 255, 0], [0, 0, 0, 255]]], np.uint8)
    assert binarise_mask(a).tolist() == [[True, False]]
