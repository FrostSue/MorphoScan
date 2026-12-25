import cv2
import numpy as np
from .utils import ensure_bgr, order_corners


class DocumentEnhancer:
    def __init__(self, adaptive_block_size: int = 21, adaptive_c: int = 10,
                 solid_ratio: float = 0.5):
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.solid_ratio = solid_ratio  # Kağıdın bu oranından koyu geniş alan baskıdır

    def _compute_target_dimensions(self, corners: np.ndarray) -> tuple[int, int]:
        tl, tr, br, bl = corners
        width_top = np.linalg.norm(tr - tl)
        width_bottom = np.linalg.norm(br - bl)
        height_left = np.linalg.norm(bl - tl)
        height_right = np.linalg.norm(br - tr)
        # Köşeler piksel merkezleridir: 0'dan 299'a uzanan kenar 300 pikseldir.
        return (round(float(max(width_top, width_bottom))) + 1,
                round(float(max(height_left, height_right))) + 1)

    def warp_perspective(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        corners = order_corners(corners)
        if not (cv2.isContourConvex(corners) and cv2.contourArea(corners) > 1):
            raise ValueError("Verilen dört köşe bir dörtgen oluşturmuyor")
        target_w, target_h = self._compute_target_dimensions(corners)
        dst = np.array([
            [0, 0],
            [target_w - 1, 0],
            [target_w - 1, target_h - 1],
            [0, target_h - 1],
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(corners, dst)
        return cv2.warpPerspective(image, M, (target_w, target_h))

    @staticmethod
    def _odd(value: int) -> int:
        return value if value % 2 == 1 else value + 1

    def _normalize_illumination(self, gray: np.ndarray) -> np.ndarray:
        k = self._odd(max(15, min(gray.shape[:2]) // 25))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        background = cv2.GaussianBlur(background, (k, k), 0).astype(np.float32) + 1.0
        normalized = gray.astype(np.float32) / background * 255.0
        return np.clip(normalized, 0, 255).astype(np.uint8)

    def _solid_print_mask(self, gray: np.ndarray, block: int) -> np.ndarray:
        """Koyu basılmış geniş alanların (şerit, logo, QR karesi) maskesi.

        Yerel eşikleme penceresine göre kalın bir koyu alanın içi, kendi çevresiyle
        aynı koyulukta olduğundan kağıt sanılır ve beyaza döner. Böyle alanlar küçük
        kopyada bulunur: dar bir kapamadan sonra bile koyu kalan yerler kalındır,
        çok geniş bir kapama da kağıdın o bölgedeki parlaklığını verir.

        Üç durumda alana dokunulmaz:

        * Tarama kenarına değiyorsa: baskı değil gölge, parmak veya masadır.
        * İçinde belirgin biçimde daha koyu yazı varsa: doldurulsa yazı kaybolur.
        * Eşik biraz gevşetilince alan hızla büyüyorsa: keskin sınırlı bir baskı
          değil, yumuşak bir gölge veya ton geçişidir.
        """
        h, w = gray.shape
        scale = min(1.0, 500 / min(h, w))
        small = cv2.resize(gray, (max(round(w * scale), 1), max(round(h * scale), 1)),
                           interpolation=cv2.INTER_AREA)
        sh, sw = small.shape
        thick = self._odd(max(round(0.6 * block * scale), 3))
        wide = self._odd(max(min(sh, sw) // 2, 3))
        filled = cv2.morphologyEx(
            small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick, thick)))
        paper = cv2.morphologyEx(
            small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (wide, wide)))
        paper = cv2.blur(paper, (wide, wide)).astype(np.float32) + 1.0

        solid = (filled < self.solid_ratio * paper).astype(np.uint8)
        relaxed = (filled < (self.solid_ratio + 0.15) * paper).astype(np.uint8)
        _, groups = cv2.connectedComponents(relaxed, connectivity=4)
        growth = np.bincount(groups.ravel()) / np.maximum(
            np.bincount(groups.ravel(), weights=solid.ravel()), 1)
        lightness = small / paper
        count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=4)
        kept = np.zeros((sh, sw), np.uint8)
        for i in range(1, count):
            x, y, bw, bh = stats[i, :4]
            if min(x, y) <= 1 or x + bw >= sw - 1 or y + bh >= sh - 1:
                continue
            box = np.s_[y:y + bh, x:x + bw]
            part = labels[box] == i
            darkest, middle = np.percentile(lightness[box][part], (5, 50))
            if middle - darkest < 0.2 and growth[groups[box][part][0]] < 1.5:
                kept[box][part] = 1

        if not kept.any():
            return np.zeros((h, w), bool)
        kept = cv2.resize(cv2.dilate(kept, np.ones((3, 3), np.uint8)), (w, h),
                          interpolation=cv2.INTER_NEAREST)
        paper = cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)
        return (kept > 0) & (gray < self.solid_ratio * paper)

    def enhance_bw(self, warped: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        normalized = self._normalize_illumination(gray)
        block = self._odd(max(self.adaptive_block_size, min(gray.shape[:2]) // 40))
        binary = cv2.adaptiveThreshold(
            normalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block,
            self.adaptive_c,
        )
        # Kağıt zemininde yerel eşiklemenin ürettiği karıncalanmayı bastırır:
        # yalnızca normalize edilmiş görüntüde gerçekten koyu olan pikseller siyah kalır.
        binary[normalized > 215] = 255
        binary[self._solid_print_mask(gray, block)] = 0
        return binary

    def process(self, image: np.ndarray, corners: np.ndarray) -> dict:
        warped = self.warp_perspective(ensure_bgr(image), corners)
        return {"warped": warped, "result_bw": self.enhance_bw(warped)}
