import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from src.utils import (
    load_image, make_sample_document, order_corners, resize_with_aspect, save_image,
)

EXPECTED = Path(__file__).parent / "expected_corners.json"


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


def test_image_round_trip_works_with_turkish_path(tmp_path):
    """OpenCV'nin kendi okuma/yazması Windows'ta bu yolda başarısız olur."""
    img = np.random.default_rng(0).integers(0, 256, (40, 30, 3), dtype=np.uint8)
    path = tmp_path / "şubat_faturası" / "ğüşıöç_İ.png"
    save_image(img, str(path))
    assert path.is_file()
    np.testing.assert_array_equal(load_image(str(path)), img)


def test_load_image_tells_missing_file_from_corrupt_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(str(tmp_path / "yok.jpg"))
    for name, content in (("bozuk.jpg", b"resim degil"), ("bos.jpg", b"")):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(ValueError):
            load_image(str(tmp_path / name))


def test_save_image_raises_when_file_cannot_be_written(tmp_path):
    (tmp_path / "engel.png").mkdir()
    with pytest.raises(OSError):
        save_image(np.zeros((10, 10), np.uint8), str(tmp_path / "engel.png"))


@pytest.mark.parametrize("index", range(1, 6))
def test_generated_samples_match_recorded_corners(index):
    """``--generate-samples`` her makinede testlerin beklediği belgeleri üretmelidir."""
    image, corners = make_sample_document(index)
    recorded = json.loads(EXPECTED.read_text(encoding="utf-8"))[f"ornek_belge_{index:02d}"]["koseler"]
    np.testing.assert_allclose(order_corners(corners), recorded, atol=1)
    np.testing.assert_array_equal(make_sample_document(index)[0], image)
