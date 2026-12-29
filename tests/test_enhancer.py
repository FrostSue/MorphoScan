import cv2
import numpy as np
import pytest

from src.enhancer import DocumentEnhancer


def test_warp_perspective_produces_upright_page_of_expected_size(scene_factory):
    corners = np.float32([[220, 90], [780, 210], [660, 1100], [90, 960]])
    scene = scene_factory(corners.tolist())
    warped = DocumentEnhancer().perspektif_duzeltme(scene, corners)
    h, w = warped.shape[:2]
    tl, tr, br, bl = corners
    # Hedef boyut, karşılıklı kenarlardan uzun olanıdır (çözünürlük kaybı olmasın).
    exp_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    exp_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    assert abs(w - exp_w) <= 2 and abs(h - exp_h) <= 2
    # Düzeltilmiş görüntünün kenarları kağıt olmalı, zemin değil.
    border = np.concatenate([warped[5, :], warped[-6, :], warped[:, 5], warped[:, -6]])
    assert np.median(border) > 200


def test_warp_accepts_corners_in_any_order(scene_factory):
    corners = np.float32([[150, 120], [750, 120], [750, 1080], [150, 1080]])
    scene = scene_factory(corners.tolist())
    enh = DocumentEnhancer()
    a = enh.perspektif_duzeltme(scene, corners)
    b = enh.perspektif_duzeltme(scene, corners[[2, 0, 3, 1]])
    assert a.shape == b.shape
    assert np.mean(cv2.absdiff(a, b)) < 1.0


def test_bw_output_is_binary():
    page = np.full((800, 600, 3), 230, np.uint8)
    cv2.putText(page, "MorphoScan", (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
    bw = DocumentEnhancer().adaptif_esikleme(page)
    assert bw.ndim == 2
    assert set(np.unique(bw).tolist()) <= {0, 255}


def test_bw_removes_shadow_and_keeps_text():
    page = np.full((800, 600), 235, np.float32)
    # Sol yarıdan sağa doğru koyulaşan gölge.
    page *= np.linspace(0.45, 1.0, 600)[None, :]
    page = cv2.cvtColor(page.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.putText(page, "TEXT", (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 3, (10, 10, 10), 8)
    bw = DocumentEnhancer().adaptif_esikleme(page)
    # Gölgeli boş kağıt beyaza dönmeli...
    blank = np.concatenate([bw[50:250].ravel(), bw[550:750].ravel()])
    assert np.mean(blank == 255) > 0.98
    # ...yazı ise siyah kalmalı.
    assert np.mean(bw[330:410, 60:380] == 0) > 0.15


def test_process_accepts_grayscale_input():
    page = np.random.default_rng(0).integers(0, 256, (400, 300), dtype=np.uint8)
    corners = np.float32([[0, 0], [299, 0], [299, 399], [0, 399]])
    out = DocumentEnhancer().goruntu_iyilestirme(page, corners)
    # Köşeler tam kareyse hiçbir piksel kaybolmaz ve görüntü değişmez.
    np.testing.assert_array_equal(out["warped"][:, :, 0], page)
    assert out["result_bw"].shape == (400, 300)


@pytest.mark.parametrize("corners", [
    [[0, 0], [100, 0], [200, 0], [300, 0]],
    [[50, 50], [50, 50], [50, 50], [50, 50]],
    [[0, 0], [200, 0], [60, 60], [0, 200]],
], ids=["dogru", "nokta", "ice_cokuk"])
def test_corners_that_are_not_a_quad_are_rejected(corners):
    with pytest.raises(ValueError, match="dörtgen"):
        DocumentEnhancer().goruntu_iyilestirme(np.full((400, 300, 3), 200, np.uint8), np.float32(corners))


@pytest.mark.parametrize("thickness", [20, 40, 100, 400])
def test_solid_black_bands_stay_black(thickness):
    page = np.full((1400, 1000, 3), 240, np.uint8)
    page[300:300 + thickness, 200:800] = 20
    bw = DocumentEnhancer().adaptif_esikleme(page)
    assert np.mean(bw[302:298 + thickness, 202:798] == 0) > 0.99
    bw[295:305 + thickness, 195:805] = 255
    assert np.mean(bw == 255) == 1.0


def test_white_text_on_black_band_is_kept():
    page = np.full((1400, 1000), 235, np.uint8)
    page[300:420, 200:800] = 25
    text = np.zeros_like(page)
    cv2.putText(text, "TOPLAM 125", (220, 385), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 8)
    page[text > 0] = 235
    bw = DocumentEnhancer().adaptif_esikleme(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR))
    band = np.s_[300:420, 200:800]
    assert np.mean(bw[band][text[band] > 0] == 255) > 0.95
    assert np.mean(bw[band][text[band] == 0] == 0) > 0.95


def test_dark_text_on_coloured_band_is_kept():
    """Renkli şeridin tamamı siyaha boyansaydı üzerindeki koyu yazı okunmazdı."""
    page = np.full((1400, 1000), 235, np.uint8)
    page[300:420, 200:800] = 100
    text = np.zeros_like(page)
    cv2.putText(text, "TOPLAM 125", (220, 385), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 8)
    page[text > 0] = 15
    bw = DocumentEnhancer().adaptif_esikleme(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR))
    band = np.s_[300:420, 200:800]
    assert np.mean(bw[band][text[band] > 0] == 0) > 0.95
    assert np.mean(bw[band][text[band] == 0] == 255) > 0.7


def test_deep_shadow_entering_from_the_edge_still_turns_white():
    page = np.full((1400, 1000), 235, np.float32)
    light = np.ones_like(page)
    light[400:1100, :450] = 0.3
    page = (page * cv2.GaussianBlur(light, (0, 0), 20)).astype(np.uint8)
    bw = DocumentEnhancer().adaptif_esikleme(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR))
    assert np.mean(bw[450:1050, :400] == 255) > 0.99


def _text_page(paper, seed=3):
    """Kağıt görüntüsüne yazı basar; (sayfa, yazı maskesi) döner."""
    text = np.zeros(paper.shape, np.uint8)
    for row in range(200, 1300, 150):
        cv2.putText(text, "Fatura 125,40", (120, row), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 5)
    page = np.where(text > 0, 40, paper)
    return cv2.cvtColor(np.clip(page, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), text > 0


def _grainy(shape):
    return 200 + np.random.default_rng(3).normal(0, 13, shape)


def _woven(shape):
    y, x = np.mgrid[:shape[0], :shape[1]]
    return 200 + 22 * np.sign(np.sin(x * 2 * np.pi / 5)) * np.sign(np.sin(y * 2 * np.pi / 5))


@pytest.mark.parametrize("texture", [_grainy, _woven], ids=["kumlu", "dokuma"])
def test_textured_paper_turns_white_and_keeps_the_text(texture):
    page, text = _text_page(texture((1400, 1000)))
    away = cv2.dilate(text.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    speckled = DocumentEnhancer(texture_gain=0).adaptif_esikleme(page)
    clean = DocumentEnhancer().adaptif_esikleme(page)
    assert np.mean(speckled[away] == 0) > 0.05  # Kural olmasaydı zemin noktalı çıkardı
    assert np.mean(clean[away] == 0) < 0.005
    assert np.mean(clean[text] == 0) > 0.95


def test_dense_print_is_not_mistaken_for_paper_texture():
    paper = np.full((1400, 1000), 235, np.uint8)
    page, _ = _text_page(paper)
    for x in range(100, 900, 8):  # Barkod: 4 piksel çizgi, 4 piksel boşluk
        page[1000:1200, x:x + 4] = 60
    page[300:330, 100:900:3] = 170  # Soluk ince baskı
    with_rule = DocumentEnhancer().adaptif_esikleme(page)
    np.testing.assert_array_equal(with_rule, DocumentEnhancer(texture_gain=0).adaptif_esikleme(page))


@pytest.mark.skipif(not hasattr(cv2, "QRCodeEncoder"), reason="OpenCV sürümünde QR üretici yok")
@pytest.mark.parametrize("module", [6, 10, 20])
def test_qr_code_is_still_readable_in_the_scan(module):
    qr = cv2.QRCodeEncoder.create().encode("https://github.com/FrostSue/MorphoScan")
    qr = cv2.resize(qr, None, fx=module, fy=module, interpolation=cv2.INTER_NEAREST)
    page = np.full((1400, 1000), 240, np.uint8)
    page[400:400 + qr.shape[0], 150:150 + qr.shape[1]] = np.minimum(qr, 240)
    bw = DocumentEnhancer().adaptif_esikleme(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR))
    assert cv2.QRCodeDetector().detectAndDecode(bw)[0] == "https://github.com/FrostSue/MorphoScan"
