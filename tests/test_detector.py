import cv2
import numpy as np
import pytest

from src.detector import DocumentDetector
from src.utils import kose_siralama

# (açıklama, köşeler, zemin rengi, gölge)
SCENES = [
    ("duz", [[150, 120], [750, 120], [750, 1080], [150, 1080]], (70, 85, 95), False),
    ("donuk", [[220, 90], [780, 210], [660, 1100], [90, 960]], (60, 60, 60), False),
    ("perspektif", [[260, 160], [640, 140], [820, 1120], [80, 1090]], (50, 90, 140), False),
    ("golgeli", [[140, 130], [760, 110], [790, 1060], [120, 1090]], (90, 110, 120), True),
    ("ahsap_zemin", [[180, 200], [720, 170], [740, 1000], [160, 1030]], (40, 90, 150), False),
]


def corner_error(found, truth):
    return float(np.abs(kose_siralama(np.float32(found)) - kose_siralama(np.float32(truth))).max())


@pytest.fixture(scope="module")
def detector():
    return DocumentDetector()


@pytest.mark.parametrize("name,corners,bg,shadow", SCENES, ids=[s[0] for s in SCENES])
def test_detects_page_corners_on_synthetic_scene(detector, scene_factory, name, corners, bg, shadow):
    scene = scene_factory(corners, background=bg, seed=len(name), shadow=shadow)
    result = detector.dort_kose_bulma(scene)
    assert not result["fallback_used"]
    # 1200 px yükseklikte 25 px ≈ görüntünün %2'si; tespit 600 px'te yapılır.
    assert corner_error(result["corners"], corners) < 25, result["corners"]


def test_page_with_dark_print_block_returns_outer_page(detector, scene_factory):
    """Sayfadaki koyu baskı bloğu (başlık şeridi, reklam) belge sanılmamalı."""
    corners = [[150, 120], [750, 120], [750, 1080], [150, 1080]]
    scene = scene_factory(corners)
    # Sayfanın ortasına büyük, koyu bir reklam bloğu bas.
    scene[450:800, 250:650] = (40, 40, 120)
    result = detector.dort_kose_bulma(scene)
    assert corner_error(result["corners"], corners) < 25


def test_page_filling_the_frame_uses_full_frame(detector):
    """Düz tarama: belge kenarı yoksa kırpılmaz, tam kare kullanılır."""
    rng = np.random.default_rng(3)
    page = np.full((1100, 850, 3), 240, np.uint8)
    for y in range(80, 1050, 40):
        page[y:y + 4, 60:int(rng.integers(400, 800))] = 30
    result = detector.dort_kose_bulma(page)
    assert result["fallback_used"]
    h, w = page.shape[:2]
    np.testing.assert_allclose(result["corners"], [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], atol=3)


@pytest.mark.parametrize("shape", [(3000, 4000, 3), (10000, 1000, 3)])
def test_full_frame_keeps_every_pixel_of_large_photos(detector, shape):
    result = detector.dort_kose_bulma(np.full(shape, 200, np.uint8))
    assert result["fallback_used"]
    h, w = shape[:2]
    np.testing.assert_array_equal(
        result["corners"], [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])


def test_dark_background_region_is_not_selected(detector, scene_factory):
    """Kağıdın yanındaki koyu düz bölge (perde, koyu dosya) belge seçilmemeli."""
    corners = [[480, 300], [820, 300], [820, 1100], [480, 1100]]
    scene = scene_factory(corners, background=(150, 150, 150))
    scene[0:900, 0:400] = (15, 15, 15)
    result = detector.dort_kose_bulma(scene)
    found = kose_siralama(np.float32(result["corners"]))
    # Seçilen bölgenin merkezi koyu alanda olmamalı.
    cx, cy = found.mean(axis=0)
    assert not (cx < 400 and cy < 900)


def test_result_contains_expected_fields(detector, scene_factory):
    result = detector.dort_kose_bulma(scene_factory([[150, 120], [750, 120], [750, 1080], [150, 1080]]))
    for key in ("corners", "corners_small", "closed_gray", "small_image", "scale",
                "fallback_used", "score"):
        assert key in result
    assert result["corners"].shape == (4, 2)
    assert 0.0 < result["score"] <= 1.0


def make_folded_receipt(background, seed):
    """İki yerden katlanmış, sağ ucu kadraj dışına taşan uzun makbuz ve köşeleri.

    Katlanan her bölme ışığı farklı aldığından katlanma çizgileri kağıt kenarı
    kadar belirgindir.
    """
    rng = np.random.default_rng(seed)
    h, w = 494, 1280
    left, top, bottom = 40, 40, 434
    img = np.empty((h, w, 3), np.float32)
    img[:] = background
    folds = np.linspace(left, w, 4).astype(int)
    for x0, x1, tone in zip(folds[:-1], folds[1:], (175, 215, 190)):
        img[top:bottom, x0:x1] = (tone - 25, tone - 6, tone)
    for y in range(90, 400, 34):
        img[y:y + 2, left + 40:w - 60] = 70
    img = cv2.GaussianBlur(img + rng.normal(0, 5, img.shape), (3, 3), 0)
    corners = [[left, top], [w - 1, top], [w - 1, bottom], [left, bottom]]
    return np.clip(img, 0, 255).astype(np.uint8), corners


@pytest.mark.parametrize("background", [(30, 55, 85), (70, 95, 125), (100, 125, 150)],
                         ids=["koyu", "orta", "acik"])
@pytest.mark.parametrize("seed", [0, 1])
def test_receipt_folded_twice_is_not_cut_at_a_fold(detector, background, seed):
    """Tek bölme değil, bütün makbuz seçilmeli."""
    image, corners = make_folded_receipt(background, seed)
    result = detector.dort_kose_bulma(image)
    assert not result["fallback_used"]
    assert corner_error(result["corners"], corners) < 25, result["corners"]


def test_score_belongs_to_the_returned_quad(detector):
    """Dış sınır kuralı başka dörtgene geçtiğinde iç bloğun puanı bildirilmemeli."""
    image, _ = make_folded_receipt((70, 95, 125), 0)
    result = detector.dort_kose_bulma(image)
    closed = detector.morfolojik_kapama(result["small_image"])
    ctx = detector._prepare_scoring(result["small_image"], closed)
    assert result["score"] == pytest.approx(detector.aday_puanlama(result["corners_small"], ctx), abs=0.02)


def test_gray_and_transparent_images_give_the_same_corners(detector, scene_factory):
    gray = cv2.cvtColor(scene_factory([[150, 120], [750, 120], [750, 1080], [150, 1080]]),
                        cv2.COLOR_BGR2GRAY)
    expected = detector.dort_kose_bulma(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))["corners"]
    for image in (gray, gray[:, :, None], cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)):
        np.testing.assert_allclose(detector.dort_kose_bulma(image)["corners"], expected)


@pytest.mark.parametrize("shape", [(1, 1, 3), (8, 600, 3), (5000, 20, 3)])
def test_too_small_image_is_rejected_with_clear_message(detector, shape):
    with pytest.raises(ValueError, match="çok küçük"):
        detector.dort_kose_bulma(np.full(shape, 200, np.uint8))


@pytest.mark.parametrize("shape", [(32, 32, 3), (32, 20000, 3), (20000, 32, 3)])
def test_smallest_accepted_and_extremely_long_images_do_not_crash(detector, shape):
    result = detector.dort_kose_bulma(np.full(shape, 200, np.uint8))
    assert result["fallback_used"]
    assert np.isfinite(result["corners"]).all()
