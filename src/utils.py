import cv2
import numpy as np
from pathlib import Path


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Görüntü yüklenemedi: {path}")
    return img


def save_image(image: np.ndarray, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, image)


def resize_with_aspect(image: np.ndarray, max_dim: int = 1024) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale == 1.0:
        return image.copy(), 1.0
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def generate_sample_document(output_dir: str = "data/samples", count: int = 3) -> list[str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []

    for i in range(count):
        canvas = np.ones((900, 700, 3), dtype=np.uint8) * 240
        doc = np.ones((700, 500, 3), dtype=np.uint8) * 252

        for row in range(60, 640, 28):
            x1 = np.random.randint(30, 50)
            x2 = np.random.randint(440, 480)
            thickness = 1 if row % 56 else 2
            color = (160, 160, 160) if row % 56 else (100, 100, 200)
            cv2.line(doc, (x1, row), (x2, row), color, thickness)

        cv2.rectangle(doc, (30, 20), (470, 55), (80, 80, 180), 2)
        cv2.putText(doc, "BELGE BASLIGI", (40, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 150), 2)

        for _ in range(6):
            rx, ry = np.random.randint(30, 440), np.random.randint(70, 600)
            rw, rh = np.random.randint(40, 120), np.random.randint(20, 60)
            cv2.rectangle(doc, (rx, ry), (rx + rw, ry + rh), (200, 180, 180), -1)

        angle = np.random.uniform(-15, 15)
        tx = np.random.randint(80, 150)
        ty = np.random.randint(100, 200)

        h_doc, w_doc = doc.shape[:2]
        cx, cy = w_doc // 2, h_doc // 2
        M_rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

        src_pts = np.float32([[0, 0], [w_doc, 0], [w_doc, h_doc], [0, h_doc]])
        dst_pts = src_pts + np.float32([
            [np.random.randint(-20, 20), np.random.randint(-20, 20)],
            [np.random.randint(-20, 20), np.random.randint(-20, 20)],
            [np.random.randint(-20, 20), np.random.randint(-20, 20)],
            [np.random.randint(-20, 20), np.random.randint(-20, 20)],
        ])
        M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
        doc_warped = cv2.warpPerspective(doc, M_persp, (w_doc, h_doc))
        doc_warped = cv2.warpAffine(doc_warped, M_rot, (w_doc, h_doc))

        shadow_mask = np.ones((900, 700), dtype=np.float32)
        sx = np.random.randint(0, 350)
        sy = np.random.randint(0, 450)
        shadow_mask[sy:sy + 300, sx:sx + 200] *= np.random.uniform(0.5, 0.8)
        shadow_mask = cv2.GaussianBlur(shadow_mask, (101, 101), 0)

        for c in range(3):
            shadow_layer = (canvas[:, :, c].astype(np.float32) * shadow_mask).astype(np.uint8)
            canvas[:, :, c] = shadow_layer

        y_off = ty
        x_off = tx
        h_paste = min(h_doc, 900 - y_off)
        w_paste = min(w_doc, 700 - x_off)
        if h_paste > 0 and w_paste > 0:
            canvas[y_off:y_off + h_paste, x_off:x_off + w_paste] = doc_warped[:h_paste, :w_paste]

        noise = np.random.randint(0, 12, canvas.shape, dtype=np.uint8)
        canvas = cv2.add(canvas, noise)

        path = str(out / f"ornek_belge_{i + 1:02d}.jpg")
        cv2.imwrite(path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(path)

    return paths
