"""PDF çıktısı: dosya yapısı, sayfa yerleşimi ve taramanın kayıpsız saklanması."""
import re
import zlib

import numpy as np
import pytest

from src.pdf import A4, MARGIN, _page_layout, pdf_olusturma
from src.utils import goruntu_kaydetme


@pytest.fixture
def scans(tmp_path):
    """Biri dikey, biri yatay iki tarama; genişlikleri 8'in katı değildir."""
    rng = np.random.default_rng(0)
    images = [np.where(rng.random(shape) < 0.2, 0, 255).astype(np.uint8)
              for shape in ((301, 203), (150, 333))]
    paths = [str(tmp_path / f"tarama_{i}.png") for i in range(2)]
    for image, path in zip(images, paths):
        goruntu_kaydetme(image, path)
    return images, paths


def test_every_scan_is_stored_without_loss(tmp_path, scans):
    images, paths = scans
    data = open(pdf_olusturma(paths, str(tmp_path / "çıktı.pdf")), "rb").read()
    found = re.findall(rb"/Width (\d+) /Height (\d+) .*?/Length (\d+) >>\nstream\n", data)
    starts = [m.end() for m in re.finditer(rb"/BitsPerComponent 1 .*?>>\nstream\n", data)]
    assert len(found) == 2
    for image, (width, height, length), start in zip(images, found, starts):
        assert image.shape == (int(height), int(width))
        rows = np.frombuffer(zlib.decompress(data[start:start + int(length)]), np.uint8)
        bits = np.unpackbits(rows.reshape(int(height), -1), axis=1)[:, :int(width)]
        np.testing.assert_array_equal(bits * 255, image)


def test_object_table_points_to_the_objects(tmp_path, scans):
    """Tablo yanlışsa bazı okuyucular dosyayı bozuk sayar."""
    data = open(pdf_olusturma(scans[1], str(tmp_path / "a.pdf")), "rb").read()
    assert data.startswith(b"%PDF-1.4") and data.endswith(b"%%EOF\n")
    table = int(re.search(rb"startxref\n(\d+)", data)[1])
    assert data[table:].startswith(b"xref\n0 9\n")
    offsets = [int(x) for x in re.findall(rb"(\d{10}) 00000 n ", data[table:])]
    assert len(offsets) == 8
    for number, offset in enumerate(offsets, 1):
        assert data[offset:].startswith(b"%d 0 obj" % number)


@pytest.mark.parametrize("width,height", [(600, 1500), (1500, 600), (1000, 1000), (90, 3000)])
def test_scan_fits_the_page_and_keeps_its_proportions(width, height):
    page_w, page_h, x, y, w, h = _page_layout(width, height)
    assert (page_w, page_h) == (A4 if height >= width else A4[::-1])
    assert x >= MARGIN - 0.01 and y >= MARGIN - 0.01
    assert x + w <= page_w - MARGIN + 0.01 and y + h <= page_h - MARGIN + 0.01
    assert w / h == pytest.approx(width / height)
