import cv2
import numpy as np
from .utils import ensure_bgr, order_corners


class DocumentEnhancer:
    def __init__(self, adaptive_block_size: int = 21, adaptive_c: int = 10):
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c

    def _compute_target_dimensions(self, corners: np.ndarray) -> tuple[int, int]:
        tl, tr, br, bl = corners
        width_top = np.linalg.norm(tr - tl)
        width_bottom = np.linalg.norm(br - bl)
        height_left = np.linalg.norm(bl - tl)
        height_right = np.linalg.norm(br - tr)
        return int(max(width_top, width_bottom)), int(max(height_left, height_right))

    def warp_perspective(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        corners = order_corners(corners)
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
        return binary

    def enhance_color(self, warped: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        enhanced_lab = cv2.merge([l_eq, a_ch, b_ch])
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        blurred = cv2.GaussianBlur(enhanced_bgr, (0, 0), 1.5)
        sharpened = cv2.addWeighted(enhanced_bgr, 1.5, blurred, -0.5, 0)
        return sharpened

    def process(self, image: np.ndarray, corners: np.ndarray, mode: str = "bw") -> dict:
        warped = self.warp_perspective(ensure_bgr(image), corners)
        result_bw = self.enhance_bw(warped)
        result_color = self.enhance_color(warped) if mode == "color" else None
        return {
            "warped": warped,
            "result_bw": result_bw,
            "result_color": result_color,
            "mode": mode,
        }
