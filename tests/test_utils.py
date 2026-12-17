import itertools

import numpy as np

from src.utils import order_corners, resize_with_aspect


def test_order_corners_returns_tl_tr_br_bl_for_any_input_order():
    expected = np.float32([[10, 20], [300, 15], [310, 400], [5, 390]])
    for perm in itertools.permutations(range(4)):
        np.testing.assert_allclose(order_corners(expected[list(perm)]), expected)


def test_order_corners_handles_strongly_rotated_quad():
    # 45 derece dönmüş kare: x+y / x-y sıralaması burada belirsizdir.
    quad = np.float32([[200, 50], [350, 200], [200, 350], [50, 200]])
    ordered = order_corners(quad[[2, 0, 3, 1]])
    assert len({tuple(p) for p in ordered.tolist()}) == 4
    # Saat yönünde dolaşım: işaretli alan pozitif olmalı.
    x, y = ordered[:, 0], ordered[:, 1]
    assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0


def test_resize_with_aspect_keeps_ratio_and_reports_scale():
    img = np.zeros((1200, 800, 3), np.uint8)
    small, scale = resize_with_aspect(img, 600)
    assert small.shape[:2] == (600, 400)
    assert abs(scale - 0.5) < 1e-6


def test_resize_with_aspect_does_not_upscale_small_images():
    img = np.zeros((300, 200, 3), np.uint8)
    small, scale = resize_with_aspect(img, 600)
    assert small.shape[:2] == (300, 200)
    assert scale == 1.0
