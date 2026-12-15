import cv2
import numpy as np
from .utils import resize_with_aspect, order_corners


class DocumentDetector:
    def __init__(
        self,
        close_kernel_size: int = 15,
        canny_low: int = 20,
        canny_high: int = 80,
        max_dim: int = 1024,
    ):
        self.close_kernel_size = close_kernel_size
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.max_dim = max_dim

    def _apply_morphological_closing(self, gray: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.close_kernel_size, self.close_kernel_size),
        )
        return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=2)

    def _enhance_contrast(self, bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        combined = cv2.addWeighted(l_eq, 0.5, a_ch, 0.25, 0)
        combined = cv2.addWeighted(combined, 1.0, b_ch, 0.25, 0)
        return combined

    def _find_document_contour(self, edges: np.ndarray) -> np.ndarray | None:
        dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        image_area = edges.shape[0] * edges.shape[1]
        for cnt in contours[:10]:
            area = cv2.contourArea(cnt)
            if area < image_area * 0.1:
                break
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                return approx

        return None

    def _fallback_corners(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        margin_x = int(w * 0.05)
        margin_y = int(h * 0.05)
        return np.array([
            [[margin_x, margin_y]],
            [[w - margin_x, margin_y]],
            [[w - margin_x, h - margin_y]],
            [[margin_x, h - margin_y]],
        ], dtype=np.int32)

    def detect(self, image: np.ndarray) -> dict:
        small, scale = resize_with_aspect(image, self.max_dim)

        closed_gray = self._apply_morphological_closing(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        enhanced = self._enhance_contrast(small)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)

        contour = self._find_document_contour(edges)
        fallback_used = False

        if contour is None:
            contour = self._fallback_corners(small)
            fallback_used = True

        corners_small = order_corners(contour.reshape(4, 2).astype(np.float32))
        corners_original = corners_small / scale

        return {
            "corners": corners_original,
            "corners_small": corners_small,
            "closed_gray": closed_gray,
            "edges": edges,
            "small_image": small,
            "scale": scale,
            "fallback_used": fallback_used,
        }
