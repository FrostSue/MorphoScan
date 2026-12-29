import zlib
from pathlib import Path

import numpy as np

from .utils import goruntu_okuma

A4 = (595.28, 841.89)  # Genişlik ve yükseklik, punto (1/72 inç)
MARGIN = 28.35         # 1 cm


def _page_layout(width: int, height: int) -> tuple[float, float, float, float, float, float]:
    """Sayfa boyutu ile taramanın sayfadaki yeri: (sayfa_g, sayfa_y, x, y, g, y).

    Yatay taramalar yatay sayfaya konur. Oran korunur, tarama sayfaya ortalanır.
    """
    page_w, page_h = A4 if height >= width else A4[::-1]
    scale = min((page_w - 2 * MARGIN) / width, (page_h - 2 * MARGIN) / height)
    w, h = width * scale, height * scale
    return page_w, page_h, (page_w - w) / 2, (page_h - h) / 2, w, h


def pdf_olusturma(scan_paths: list[str], path: str) -> str:
    """Siyah-beyaz taramaları, her sayfada bir tarama olacak şekilde tek PDF'te toplar.

    PDF biçiminin gereken kısmı küçük olduğundan ek kütüphane kullanılmaz. Taramalar
    piksel başına bir bit ile ve kayıpsız saklanır.
    """
    offsets = []
    with Path(path).open("wb") as f:
        def add(body: bytes, stream: bytes | None = None) -> None:
            offsets.append(f.tell())
            f.write(b"%d 0 obj\n" % len(offsets) + body)
            if stream is not None:
                f.write(b"\nstream\n" + stream + b"\nendstream")
            f.write(b"\nendobj\n")

        f.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        # Her tarama üç nesnedir: sayfa, çizim komutu ve görüntü. İlk sayfa 3 numaradır.
        pages = [3 + 3 * i for i in range(len(scan_paths))]
        add(b"<< /Type /Catalog /Pages 2 0 R >>")
        add(b"<< /Type /Pages /Count %d /Kids [%s] >>"
            % (len(pages), b" ".join(b"%d 0 R" % n for n in pages)))
        for number, scan_path in zip(pages, scan_paths):
            scan = goruntu_okuma(scan_path)[:, :, 0]
            height, width = scan.shape
            page_w, page_h, x, y, w, h = _page_layout(width, height)
            add(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Contents %d 0 R "
                b"/Resources << /XObject << /Tarama %d 0 R >> >> >>"
                % (page_w, page_h, number + 1, number + 2))
            draw = b"q %.3f 0 0 %.3f %.3f %.3f cm /Tarama Do Q" % (w, h, x, y)
            add(b"<< /Length %d >>" % len(draw), draw)
            bits = zlib.compress(np.packbits(scan > 127, axis=1).tobytes(), 9)
            add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
                b"/BitsPerComponent 1 /Filter /FlateDecode /Length %d >>"
                % (width, height, len(bits)), bits)

        table = f.tell()
        f.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(offsets) + 1))
        f.write(b"".join(b"%010d 00000 n \n" % offset for offset in offsets))
        f.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
                % (len(offsets) + 1, table))
    return str(path)
