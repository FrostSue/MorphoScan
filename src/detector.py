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
        min_area_ratio: float = 0.10,
        max_area_ratio: float = 0.92,
        edge_margin_ratio: float = 0.03,
    ):
        self.close_kernel_size = close_kernel_size
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.max_dim = max_dim
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.edge_margin_ratio = edge_margin_ratio

    # ------------------------------------------------------------------
    # Preprocessing helpers
    # ------------------------------------------------------------------

    def _apply_morphological_closing(self, gray: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.close_kernel_size, self.close_kernel_size),
        )
        return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=2)

    def _channel_lab_clahe(self, bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        combined = cv2.addWeighted(l_eq, 0.5, a_ch, 0.25, 0)
        combined = cv2.addWeighted(combined, 1.0, b_ch, 0.25, 0)
        return combined

    def _channel_saturation(self, bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        v_eq = clahe.apply(v)
        combined = cv2.addWeighted(v_eq, 0.6, s, 0.4, 0)
        return combined

    def _channel_gray_clahe(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _run_canny(self, channel: np.ndarray, sigma: float = 0.5) -> np.ndarray:
        blurred = cv2.GaussianBlur(channel, (5, 5), 0)
        v = np.median(blurred)
        lo = int(max(0, (1.0 - sigma) * v))
        hi = int(min(255, (1.0 + sigma) * v))
        lo = max(lo, self.canny_low)
        hi = max(hi, self.canny_high)
        edges = cv2.Canny(blurred, lo, hi)
        return cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    # ------------------------------------------------------------------
    # Contour scoring
    # ------------------------------------------------------------------

    def _score_contour(
        self,
        approx: np.ndarray,
        image_area: int,
        img_h: int,
        img_w: int,
    ) -> float:
        pts = approx.reshape(4, 2).astype(np.float32)
        area = cv2.contourArea(approx)

        area_ratio = area / image_area
        if area_ratio < self.min_area_ratio or area_ratio > self.max_area_ratio:
            return -1.0

        margin_x = img_w * self.edge_margin_ratio
        margin_y = img_h * self.edge_margin_ratio
        too_close = sum(
            1 for p in pts
            if p[0] < margin_x or p[0] > img_w - margin_x
            or p[1] < margin_y or p[1] > img_h - margin_y
        )
        if too_close >= 3:
            return -1.0

        ordered = order_corners(pts)
        tl, tr, br, bl = ordered
        w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        if min(w, h) < 1:
            return -1.0
        aspect = max(w, h) / min(w, h)
        if aspect > 8.0:
            return -1.0

        hull = cv2.convexHull(approx)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0.0

        ideal_ratio = 0.50
        area_score = 1.0 - abs(area_ratio - ideal_ratio) / ideal_ratio
        area_score = max(0.0, area_score)

        edge_score = 1.0 - (too_close / 4.0)
        convexity_score = convexity
        aspect_score = max(0.0, 1.0 - (aspect - 1.0) / 7.0)

        return area_score * 0.35 + convexity_score * 0.30 + aspect_score * 0.20 + edge_score * 0.15

    # ------------------------------------------------------------------
    # Contour search over one edge map
    # ------------------------------------------------------------------

    def _search_contours(
        self,
        edges: np.ndarray,
        image_area: int,
        img_h: int,
        img_w: int,
    ) -> tuple[np.ndarray | None, float]:
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        best_approx = None
        best_score = -1.0

        for cnt in contours[:15]:
            if cv2.contourArea(cnt) < image_area * self.min_area_ratio:
                break
            peri = cv2.arcLength(cnt, True)
            for eps in [0.02, 0.03, 0.05]:
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4:
                    score = self._score_contour(approx, image_area, img_h, img_w)
                    if score > best_score:
                        best_score = score
                        best_approx = approx
                    break

            if best_score > 0.75:
                break

        return best_approx, best_score

    # ------------------------------------------------------------------
    # Fallback strategies
    # ------------------------------------------------------------------

    def _minrect_fallback(
        self, image: np.ndarray, edges: np.ndarray
    ) -> np.ndarray:
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return self._center_crop_corners(image)
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect).astype(np.float32)
        return box

    def _center_crop_corners(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        mx = int(w * 0.08)
        my = int(h * 0.08)
        return np.array(
            [[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> dict:
        small, scale = resize_with_aspect(image, self.max_dim)
        h, w = small.shape[:2]
        image_area = h * w

        closed_gray = self._apply_morphological_closing(
            cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        )

        strategies = [
            self._channel_lab_clahe(small),
            self._channel_saturation(small),
            self._channel_gray_clahe(small),
        ]

        best_approx = None
        best_score = -1.0
        best_edges = None

        for channel in strategies:
            edges = self._run_canny(channel)
            approx, score = self._search_contours(edges, image_area, h, w)
            if score > best_score:
                best_score = score
                best_approx = approx
                best_edges = edges

        fallback_used = False
        if best_approx is None or best_score < 0.05:
            fallback_used = True
            combined_edges = np.zeros((h, w), dtype=np.uint8)
            for ch in strategies:
                combined_edges = cv2.bitwise_or(combined_edges, self._run_canny(ch))
            best_approx_fb = self._minrect_fallback(small, combined_edges)
            corners_small = order_corners(best_approx_fb)
            if best_edges is None:
                best_edges = combined_edges
        else:
            corners_small = order_corners(
                best_approx.reshape(4, 2).astype(np.float32)
            )

        corners_original = corners_small / scale

        return {
            "corners": corners_original,
            "corners_small": corners_small,
            "closed_gray": closed_gray,
            "edges": best_edges if best_edges is not None else np.zeros((h, w), np.uint8),
            "small_image": small,
            "scale": scale,
            "fallback_used": fallback_used,
            "score": best_score,
        }
