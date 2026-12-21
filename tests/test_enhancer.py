import cv2
import numpy as np

from src.enhancer import DocumentEnhancer


def test_warp_perspective_produces_upright_page_of_expected_size(scene_factory):
    corners = np.float32([[220, 90], [780, 210], [660, 1100], [90, 960]])
    scene = scene_factory(corners.tolist())
    warped = DocumentEnhancer().warp_perspective(scene, corners)
    h, w = warped.shape[:2]
    tl, tr, br, bl = corners
    # Hedef boyut, karşılıklı kenarlardan uzun olanıdır (çözünürlük kaybı olmasın).
    exp_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    exp_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    assert abs(w - exp_w) <= 1 and abs(h - exp_h) <= 1
    # Düzeltilmiş görüntünün kenarları kağıt olmalı, zemin değil.
    border = np.concatenate([warped[5, :], warped[-6, :], warped[:, 5], warped[:, -6]])
    assert np.median(border) > 200


def test_warp_accepts_corners_in_any_order(scene_factory):
    corners = np.float32([[150, 120], [750, 120], [750, 1080], [150, 1080]])
    scene = scene_factory(corners.tolist())
    enh = DocumentEnhancer()
    a = enh.warp_perspective(scene, corners)
    b = enh.warp_perspective(scene, corners[[2, 0, 3, 1]])
    assert a.shape == b.shape
    assert np.mean(cv2.absdiff(a, b)) < 1.0


def test_bw_output_is_binary():
    page = np.full((800, 600, 3), 230, np.uint8)
    cv2.putText(page, "MorphoScan", (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
    bw = DocumentEnhancer().enhance_bw(page)
    assert bw.ndim == 2
    assert set(np.unique(bw).tolist()) <= {0, 255}


def test_bw_removes_shadow_and_keeps_text():
    page = np.full((800, 600), 235, np.float32)
    # Sol yarıdan sağa doğru koyulaşan gölge.
    page *= np.linspace(0.45, 1.0, 600)[None, :]
    page = cv2.cvtColor(page.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.putText(page, "TEXT", (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 3, (10, 10, 10), 8)
    bw = DocumentEnhancer().enhance_bw(page)
    # Gölgeli boş kağıt beyaza dönmeli...
    blank = np.concatenate([bw[50:250].ravel(), bw[550:750].ravel()])
    assert np.mean(blank == 255) > 0.98
    # ...yazı ise siyah kalmalı.
    assert np.mean(bw[330:410, 60:380] == 0) > 0.15


def test_color_mode_keeps_three_channels():
    page = np.full((400, 300, 3), 200, np.uint8)
    out = DocumentEnhancer().enhance_color(page)
    assert out.shape == page.shape


def test_process_accepts_grayscale_input():
    page = np.full((400, 300), 200, np.uint8)
    corners = np.float32([[0, 0], [299, 0], [299, 399], [0, 399]])
    out = DocumentEnhancer().process(page, corners, mode="color")
    assert out["result_bw"].ndim == 2
    assert out["result_color"].shape[2] == 3
