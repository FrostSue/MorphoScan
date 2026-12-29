import itertools
import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.utils import (
    ensure_bgr, goruntu_okuma, make_sample_document, kose_siralama, goruntu_kucultme, goruntu_kaydetme,
)

EXPECTED = Path(__file__).parent / "expected_corners.json"


def test_order_corners_returns_tl_tr_br_bl_for_any_input_order():
    expected = np.float32([[10, 20], [300, 15], [310, 400], [5, 390]])
    for perm in itertools.permutations(range(4)):
        np.testing.assert_allclose(kose_siralama(expected[list(perm)]), expected)


def test_order_corners_handles_strongly_rotated_quad():
    # 45 derece dönmüş kare: x+y / x-y sıralaması burada belirsizdir.
    quad = np.float32([[200, 50], [350, 200], [200, 350], [50, 200]])
    ordered = kose_siralama(quad[[2, 0, 3, 1]])
    assert len({tuple(p) for p in ordered.tolist()}) == 4
    # Saat yönünde dolaşım: işaretli alan pozitif olmalı.
    x, y = ordered[:, 0], ordered[:, 1]
    assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0


def test_resize_with_aspect_keeps_ratio_and_reports_scale():
    img = np.zeros((1200, 800, 3), np.uint8)
    small, scale = goruntu_kucultme(img, 600)
    assert small.shape[:2] == (600, 400)
    assert abs(scale - 0.5) < 1e-6


def test_resize_with_aspect_does_not_upscale_small_images():
    img = np.zeros((300, 200, 3), np.uint8)
    small, scale = goruntu_kucultme(img, 600)
    assert small.shape[:2] == (300, 200)
    assert scale == 1.0


def test_image_round_trip_works_with_turkish_path(tmp_path):
    """OpenCV'nin kendi okuma/yazması Windows'ta bu yolda başarısız olur."""
    img = np.random.default_rng(0).integers(0, 256, (40, 30, 3), dtype=np.uint8)
    path = tmp_path / "şubat_faturası" / "ğüşıöç_İ.png"
    goruntu_kaydetme(img, str(path))
    assert path.is_file()
    np.testing.assert_array_equal(goruntu_okuma(str(path)), img)


def test_load_image_tells_missing_file_from_corrupt_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        goruntu_okuma(str(tmp_path / "yok.jpg"))
    for name, content in (("bozuk.jpg", b"resim degil"), ("bos.jpg", b"")):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(ValueError):
            goruntu_okuma(str(tmp_path / name))


def test_load_image_rejects_gigapixel_header_with_value_error(tmp_path):
    """OpenCV bu dosyada None dönmek yerine hata verir; toplu işlem durmamalı."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", 60000, 60000, 8, 2, 0, 0, 0)
    (tmp_path / "dev.png").write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\0" * 100)) + chunk(b"IEND", b""))
    with pytest.raises(ValueError):
        goruntu_okuma(str(tmp_path / "dev.png"))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_transparent_png_is_read_on_white_paper(tmp_path, dtype):
    full = np.iinfo(dtype).max
    page = np.zeros((40, 30, 4), dtype)  # Saydam zemin üzerinde siyah yazı
    page[10:20, 5:25, 3] = full
    goruntu_kaydetme(page, str(tmp_path / "saydam.png"))
    img = goruntu_okuma(str(tmp_path / "saydam.png"))
    assert img.dtype == np.uint8 and img.shape == (40, 30, 3)
    assert (img[10:20, 5:25] == 0).all()
    assert (img[:10] == 255).all()
    np.testing.assert_array_equal(ensure_bgr((page // (full // 255)).astype(np.uint8)), img)


def test_phone_photo_is_rotated_by_its_exif_orientation(tmp_path):
    """Telefonlar dikey çekimi yan kaydedip yönü EXIF'e yazar."""
    image = np.full((60, 100, 3), 255, np.uint8)
    image[:, :50] = 0
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    tiff = b"MM\x00\x2a" + struct.pack(">IH", 8, 1) + struct.pack(">HHIHH", 0x0112, 3, 1, 6, 0) + bytes(4)
    exif = b"Exif\x00\x00" + tiff
    (tmp_path / "telefon.jpg").write_bytes(
        jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:])
    img = goruntu_okuma(str(tmp_path / "telefon.jpg"))
    assert img.shape[:2] == (100, 60)
    assert img[:40].mean() < 20 and img[60:].mean() > 235


def test_save_image_raises_when_file_cannot_be_written(tmp_path):
    (tmp_path / "engel.png").mkdir()
    with pytest.raises(OSError):
        goruntu_kaydetme(np.zeros((10, 10), np.uint8), str(tmp_path / "engel.png"))


@pytest.mark.parametrize("index", range(1, 6))
def test_generated_samples_match_recorded_corners(index):
    """``--generate-samples`` her makinede testlerin beklediği belgeleri üretmelidir."""
    image, corners = make_sample_document(index)
    recorded = json.loads(EXPECTED.read_text(encoding="utf-8"))[f"ornek_belge_{index:02d}"]["koseler"]
    np.testing.assert_allclose(kose_siralama(corners), recorded, atol=1)
    np.testing.assert_array_equal(make_sample_document(index)[0], image)
