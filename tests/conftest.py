import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_scene(corners, size=(900, 1200), background=(70, 85, 95), seed=0, shadow=False):
    """Bilinen köşelere yerleştirilmiş yazılı bir sayfa içeren sentetik fotoğraf."""
    rng = np.random.default_rng(seed)
    w, h = size
    page = np.full((1100, 850, 3), 245, np.uint8)
    for y in range(120, 1000, 38):
        x_end = int(rng.integers(450, 760))
        cv2.line(page, (90, y), (x_end, y), (40, 40, 40), 3)
    cv2.rectangle(page, (90, 40), (500, 90), (60, 60, 160), -1)

    scene = np.empty((h, w, 3), np.uint8)
    scene[:] = background
    noise = rng.normal(0, 6, scene.shape)
    scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    src = np.float32([[0, 0], [849, 0], [849, 1099], [0, 1099]])
    M = cv2.getPerspectiveTransform(src, np.float32(corners))
    cv2.warpPerspective(page, M, (w, h), dst=scene, borderMode=cv2.BORDER_TRANSPARENT)

    if shadow:
        mask = np.zeros((h, w), np.float32)
        cv2.circle(mask, (int(w * 0.35), int(h * 0.4)), int(w * 0.3), 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 60)
        scene = (scene.astype(np.float32) * (1.0 - 0.45 * mask[..., None])).astype(np.uint8)
    return scene


@pytest.fixture
def scene_factory():
    return make_scene
