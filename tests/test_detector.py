import numpy as np
import pytest

from src.detector import DocumentDetector
from src.utils import order_corners

# (açıklama, köşeler, zemin rengi, gölge)
SCENES = [
    ("duz", [[150, 120], [750, 120], [750, 1080], [150, 1080]], (70, 85, 95), False),
    ("donuk", [[220, 90], [780, 210], [660, 1100], [90, 960]], (60, 60, 60), False),
    ("perspektif", [[260, 160], [640, 140], [820, 1120], [80, 1090]], (50, 90, 140), False),
    ("golgeli", [[140, 130], [760, 110], [790, 1060], [120, 1090]], (90, 110, 120), True),
    ("ahsap_zemin", [[180, 200], [720, 170], [740, 1000], [160, 1030]], (40, 90, 150), False),
]


def corner_error(found, truth):
    return float(np.abs(order_corners(np.float32(found)) - order_corners(np.float32(truth))).max())


@pytest.fixture(scope="module")
def detector():
    return DocumentDetector()


@pytest.mark.parametrize("name,corners,bg,shadow", SCENES, ids=[s[0] for s in SCENES])
def test_detects_page_corners_on_synthetic_scene(detector, scene_factory, name, corners, bg, shadow):
    scene = scene_factory(corners, background=bg, seed=len(name), shadow=shadow)
    result = detector.detect(scene)
    assert not result["fallback_used"]
    # 1200 px yükseklikte 25 px ≈ görüntünün %2'si; tespit 600 px'te yapılır.
    assert corner_error(result["corners"], corners) < 25, result["corners"]


def test_page_with_dark_print_block_returns_outer_page(detector, scene_factory):
    """Sayfadaki koyu baskı bloğu (başlık şeridi, reklam) belge sanılmamalı."""
    corners = [[150, 120], [750, 120], [750, 1080], [150, 1080]]
    scene = scene_factory(corners)
    # Sayfanın ortasına büyük, koyu bir reklam bloğu bas.
    scene[450:800, 250:650] = (40, 40, 120)
    result = detector.detect(scene)
    assert corner_error(result["corners"], corners) < 25


def test_page_filling_the_frame_uses_full_frame(detector):
    """Düz tarama: belge kenarı yoksa kırpılmaz, tam kare kullanılır."""
    rng = np.random.default_rng(3)
    page = np.full((1100, 850, 3), 240, np.uint8)
    for y in range(80, 1050, 40):
        page[y:y + 4, 60:int(rng.integers(400, 800))] = 30
    result = detector.detect(page)
    assert result["fallback_used"]
    h, w = page.shape[:2]
    np.testing.assert_allclose(result["corners"], [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], atol=3)


def test_dark_background_region_is_not_selected(detector, scene_factory):
    """Kağıdın yanındaki koyu düz bölge (perde, koyu dosya) belge seçilmemeli."""
    corners = [[480, 300], [820, 300], [820, 1100], [480, 1100]]
    scene = scene_factory(corners, background=(150, 150, 150))
    scene[0:900, 0:400] = (15, 15, 15)
    result = detector.detect(scene)
    found = order_corners(np.float32(result["corners"]))
    # Seçilen bölgenin merkezi koyu alanda olmamalı.
    cx, cy = found.mean(axis=0)
    assert not (cx < 400 and cy < 900)


def test_result_contains_expected_fields(detector, scene_factory):
    result = detector.detect(scene_factory([[150, 120], [750, 120], [750, 1080], [150, 1080]]))
    for key in ("corners", "corners_small", "closed_gray", "edges", "small_image", "scale",
                "fallback_used", "score"):
        assert key in result
    assert result["corners"].shape == (4, 2)
    assert 0.0 < result["score"] <= 1.0
