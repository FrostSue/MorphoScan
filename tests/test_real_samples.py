"""Gerçek fotoğraflar üzerinde regresyon testi.

Gerçek örnek görseller lisans nedeniyle depoya eklenmez; ``data/samples``
klasöründe bulunmayan görseller atlanır. ``expected_corners.json`` geliştirmede
kullanılan fotoğrafların, ``unseen_photos.json`` ise yalnızca son ölçümde kullanılan
fotoğrafların sonucunu tutar. ``koseler`` belgenin elle işaretlenmiş gerçek köşeleridir
(``ornek_belge_*`` için üreticinin bildirdiği köşeler). Her görselin durumu:

- ``dogru``: belge sınırı doğru bulunur; köşeler kayıtlı dörtgenle örtüşmeli ve
  hiçbir köşe görüntü köşegeninin %3'ünden fazla kaymamalıdır. Belge kareyi
  doldurduğunda yamuk bir sonuç bile yüksek örtüşme verdiğinden köşe kontrolü gereklidir.
- ``tam_kare``: sistem güvenilir kenar bulamaz ve tam kareye düşer.
- ``hatali``: bilinen sınırlama; test beklenen hata olarak işaretlenir.

İsteğe bağlı alanlar: ``not`` sonucun nedenini açıklar; ``dogru_sonuc`` tam karenin
zaten doğru cevap olduğunu (düz tarama) belirtir ve yalnızca doğruluk grafiğinde
kullanılır; ``tam_kare_da_dogru`` görünen kağıt sınırının da tam karenin de kabul
edildiği düz taramalardır. ``kaynak`` fotoğrafın sayfasıdır; köşeler 1280 piksel
genişliğindeki sürüme göredir (``yeni_`` önekini taşıyan adla kaydedilmelidir).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detector import DocumentDetector

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
EXPECTED = {}
for name in ("expected_corners.json", "unseen_photos.json"):
    EXPECTED.update(json.loads((Path(__file__).parent / name).read_text(encoding="utf-8")))


def _find(stem: str) -> Path | None:
    hits = sorted(SAMPLES.glob(stem + ".*"))
    return hits[0] if hits else None


def _iou(a, b, shape) -> float:
    ma, mb = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    cv2.fillPoly(ma, [np.int32(a)], 1)
    cv2.fillPoly(mb, [np.int32(b)], 1)
    return float(np.logical_and(ma, mb).sum() / max(np.logical_or(ma, mb).sum(), 1))


def _params():
    for stem, info in sorted(EXPECTED.items()):
        marks = [pytest.mark.xfail(reason=info.get("not", ""), strict=False)] if info["durum"] == "hatali" else []
        yield pytest.param(stem, info, id=stem, marks=marks)


@pytest.fixture(scope="module")
def detector():
    return DocumentDetector()


@pytest.mark.parametrize("stem,info", list(_params()))
def test_real_sample(detector, stem, info):
    path = _find(stem)
    if path is None:
        pytest.skip(f"{stem} yerelde yok (gerçek görseller depoda tutulmaz)")
    img = cv2.imread(str(path))
    result = detector.dort_kose_bulma(img)
    if info.get("tam_kare_da_dogru") and result["fallback_used"]:
        return
    if info["durum"] == "tam_kare":
        assert result["fallback_used"]
    else:
        assert not result["fallback_used"]
        assert _iou(result["corners"], info["koseler"], img.shape[:2]) > 0.85
        shift = np.linalg.norm(result["corners"] - np.float32(info["koseler"]), axis=1).max()
        assert shift < 0.03 * np.hypot(*img.shape[:2])
