import cv2
import numpy as np
from pathlib import Path


def goruntu_okuma(path: str) -> np.ndarray:
    """Görüntüyü BGR olarak okur.

    ``cv2.imread`` Windows'ta Türkçe karakterli yolları açamadığından dosya
    NumPy ile okunur ve bellekte çözülür. Saydam pikseller beyaz kağıt sayılır.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    img = raw = None
    try:
        if data.size:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None and bytes(data[:2]) != b"\xff\xd8":  # JPEG'de saydamlık olmaz
            raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        # OpenCV bir milyar pikselden büyük veya başlığı bozuk dosyada None dönmez, hata verir.
        raise ValueError(f"Görüntü okunamadı, dosya bozuk veya çok büyük: {path}") from exc
    if img is None:
        raise ValueError(f"Görüntü okunamadı, dosya bozuk veya desteklenmiyor: {path}")
    if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.shape[:2] == img.shape[:2]:
        return _over_white(img, raw[:, :, 3])
    return img


def _over_white(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Saydam görüntüyü beyaz zemine yerleştirir; saydamlık atılsaydı zemin siyah çıkardı."""
    limit = np.iinfo(alpha.dtype).max if alpha.dtype.kind == "u" else 1.0
    if alpha.min() >= limit:
        return bgr
    share = alpha[:, :, None].astype(np.float32) / limit
    return np.clip(bgr * share + 255.0 * (1.0 - share) + 0.5, 0, 255).astype(np.uint8)


def goruntu_kaydetme(image: np.ndarray, path: str) -> None:
    """Görüntüyü uzantısına göre kodlayıp yazar; yazılamazsa sessiz kalmaz, hata verir."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(target.suffix, image)
    if not ok:
        raise OSError(f"Görüntü kaydedilemedi: {path}")
    data.tofile(path)


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Gri veya saydamlık kanallı görüntüyü 3 kanallı BGR'ye çevirir."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return _over_white(image[:, :, :3], image[:, :, 3])
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Desteklenmeyen görüntü biçimi: {image.shape}")


def goruntu_kucultme(image: np.ndarray, max_dim: int = 1024) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale == 1.0:
        return image.copy(), 1.0
    new_w = max(int(w * scale), 2)
    new_h = max(int(h * scale), 2)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def kose_siralama(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def make_sample_document(index: int) -> tuple[np.ndarray, np.ndarray]:
    """``index`` numaralı sentetik belge fotoğrafını ve gerçek köşelerini üretir.

    Tohum sabit olduğundan aynı numara her zaman aynı belgeyi verir; testler
    beklenen köşeleri buna göre bilir. ``RandomState`` akışı NumPy sürümleri
    arasında değişmediği için ``default_rng`` yerine tercih edilmiştir.
    """
    rng = np.random.RandomState(index)
    canvas = np.ones((900, 700, 3), dtype=np.uint8) * 240
    doc = np.ones((700, 500, 3), dtype=np.uint8) * 252

    for row in range(60, 640, 28):
        x1 = rng.randint(30, 50)
        x2 = rng.randint(440, 480)
        thickness = 1 if row % 56 else 2
        color = (160, 160, 160) if row % 56 else (100, 100, 200)
        cv2.line(doc, (x1, row), (x2, row), color, thickness)

    cv2.rectangle(doc, (30, 20), (470, 55), (80, 80, 180), 2)
    cv2.putText(doc, "BELGE BASLIGI", (40, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 150), 2)

    for _ in range(6):
        rx, ry = rng.randint(30, 440), rng.randint(70, 600)
        rw, rh = rng.randint(40, 120), rng.randint(20, 60)
        cv2.rectangle(doc, (rx, ry), (rx + rw, ry + rh), (200, 180, 180), -1)

    bg_tone = rng.randint(90, 170)
    canvas[:] = (bg_tone, bg_tone + rng.randint(-15, 15), bg_tone - rng.randint(0, 30))
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    canvas = cv2.GaussianBlur(
        cv2.add(canvas, rng.randint(0, 25, canvas.shape, dtype=np.uint8)), (3, 3), 0
    )

    h_doc, w_doc = doc.shape[:2]
    angle = np.deg2rad(rng.uniform(-15, 15))
    scale = rng.uniform(0.8, 0.95)
    cx, cy = 350 + rng.randint(-30, 30), 450 + rng.randint(-30, 30)
    base = np.float32([[-w_doc / 2, -h_doc / 2], [w_doc / 2, -h_doc / 2],
                       [w_doc / 2, h_doc / 2], [-w_doc / 2, h_doc / 2]]) * scale
    rot = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    dst_pts = base @ rot.T + np.float32([cx, cy])
    dst_pts += rng.uniform(-25, 25, (4, 2)).astype(np.float32)
    dst_pts[:, 0] = np.clip(dst_pts[:, 0], 10, 690)
    dst_pts[:, 1] = np.clip(dst_pts[:, 1], 10, 890)

    src_pts = np.float32([[0, 0], [w_doc, 0], [w_doc, h_doc], [0, h_doc]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    cv2.warpPerspective(doc, M, (700, 900), dst=canvas, borderMode=cv2.BORDER_TRANSPARENT)

    shadow_mask = np.ones((900, 700), dtype=np.float32)
    sx = rng.randint(0, 400)
    sy = rng.randint(0, 500)
    shadow_mask[sy:sy + 400, sx:sx + 300] *= rng.uniform(0.55, 0.8)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (151, 151), 0)
    canvas = (canvas.astype(np.float32) * shadow_mask[:, :, None]).astype(np.uint8)

    noise = rng.randint(0, 12, canvas.shape, dtype=np.uint8)
    canvas = cv2.add(canvas, noise)
    return canvas, dst_pts


def generate_sample_document(output_dir: str = "data/samples", count: int = 3) -> list[str]:
    paths = []
    for i in range(1, count + 1):
        image, _ = make_sample_document(i)
        path = str(Path(output_dir) / f"ornek_belge_{i:02d}.jpg")
        goruntu_kaydetme(image, path)
        paths.append(path)
    return paths
