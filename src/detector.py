import itertools

import cv2
import numpy as np

from .utils import ensure_bgr, order_corners, resize_with_aspect


class DocumentDetector:
    """Morfolojik kapama + aday dörtgen puanlama ile belge köşe tespiti.

    1. Görüntü küçültülür ve renkli morfolojik kapama ile yazılar silinir;
       geriye kağıdın düz yüzeyi ve gerçek sınırları kalır.
    2. Üç kaynaktan dörtgen adaylar üretilir: Canny konturları, bölge
       maskeleri (Otsu + K-means) ve Hough doğruları. Görüntü sınırları
       sanal doğru sayıldığından kadraj dışına taşan belgeler de aday olur.
    3. Her aday, kenarları boyunca hizalı gradyan ve iç/dış renk ayrımı
       ile puanlanır. Belge içindeki baskı blokları (reklam, tablo) kağıt
       üzerinde duran koyu bloklar olarak tanınır ve dış sınır tercih edilir.
       Hiçbir aday yeterince güçlü değilse fotoğraf kırpılmaz, tam kare döner.
    """

    MIN_SIDE = 32  # Bundan küçük görüntüde belge kenarı aranacak kadar piksel yoktur.

    def __init__(
        self,
        close_kernel_size: int = 15,
        canny_low: int = 20,
        canny_high: int = 80,
        max_dim: int = 600,
        min_area_ratio: float = 0.08,
        full_frame_score: float = 0.45,
    ):
        self.close_kernel_size = close_kernel_size
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.max_dim = max_dim
        self.min_area_ratio = min_area_ratio
        self.full_frame_score = full_frame_score

    # ------------------------------------------------------------------
    # Aşama 1: Morfolojik kapama ve gradyan haritası
    # ------------------------------------------------------------------

    def _apply_morphological_closing(self, image: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.close_kernel_size, self.close_kernel_size)
        )
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=2)

    # ------------------------------------------------------------------
    # Aşama 2: Aday dörtgen üretimi
    # ------------------------------------------------------------------

    @staticmethod
    def _max_area_quad(hull: np.ndarray) -> np.ndarray | None:
        pts = hull.reshape(-1, 2).astype(np.float32)
        if len(pts) > 12:
            peri = cv2.arcLength(pts.reshape(-1, 1, 2), True)
            for eps in (0.005, 0.01, 0.02, 0.03, 0.05):
                approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps * peri, True)
                if len(approx) <= 12:
                    pts = approx.reshape(-1, 2).astype(np.float32)
                    break
        if len(pts) < 4:
            return None
        combos = np.array(list(itertools.combinations(range(len(pts)), 4)))
        quads = pts[combos]
        x, y = quads[..., 0], quads[..., 1]
        areas = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))
        return quads[int(np.argmax(areas))]

    def _quads_from_contour(self, cnt: np.ndarray) -> list[np.ndarray]:
        quads = []
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.04):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                quads.append(approx.reshape(4, 2).astype(np.float32))
                break
        quad = self._max_area_quad(hull)
        if quad is not None:
            quads.append(quad)
        return quads

    def _edge_candidates(self, closed: np.ndarray, closed_lab: np.ndarray, area: int):
        hsv = cv2.cvtColor(closed, cv2.COLOR_BGR2HSV)
        channels = [cv2.cvtColor(closed, cv2.COLOR_BGR2GRAY), closed_lab[:, :, 1],
                    closed_lab[:, :, 2], hsv[:, :, 1]]
        cands = []
        runs = [(ch, self.canny_low, self.canny_high) for ch in channels]
        runs.append((channels[0], self.canny_low // 2, self.canny_high // 2))
        for ch, lo, hi in runs:
            blurred = cv2.GaussianBlur(ch, (5, 5), 0)
            edges = cv2.Canny(blurred, lo, hi)
            edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
                if cv2.contourArea(cv2.convexHull(cnt)) < area * self.min_area_ratio:
                    continue
                cands.extend(self._quads_from_contour(cnt))
        return cands

    @staticmethod
    def _intersect(l1: tuple, l2: tuple) -> np.ndarray | None:
        (r1, t1), (r2, t2) = l1, l2
        a = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]], dtype=np.float64)
        if abs(np.linalg.det(a)) < 1e-6:
            return None
        return np.linalg.solve(a, np.array([r1, r2], dtype=np.float64)).astype(np.float32)

    @staticmethod
    def _fit_line(pts: np.ndarray, rng: np.random.Generator, tol: float = 4.0):
        """RANSAC ile doğru oturtur; (rho, theta, iç nokta oranı) döner.

        Hafif kıvrık kağıt kenarı tam düz olmadığından tolerans geniş tutulur ve
        son doğru iç noktalara Huber kaybıyla oturtulur: kenarın ortalamasını izler.
        """
        best = None
        for _ in range(60):
            a, b = pts[rng.choice(len(pts), 2, replace=False)]
            d = b - a
            norm = np.hypot(*d)
            if norm < 1e-6:
                continue
            n = np.array([-d[1], d[0]]) / norm
            inliers = np.abs((pts - a) @ n) < tol
            if best is None or inliers.sum() > best.sum():
                best = inliers
        if best is None or best.sum() < 2:
            return None
        vx, vy, x0, y0 = cv2.fitLine(pts[best].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        theta = np.arctan2(vx, -vy) % (2 * np.pi)
        rho = x0 * np.cos(theta) + y0 * np.sin(theta)
        if rho < 0:
            rho, theta = -rho, (theta + np.pi) % (2 * np.pi)
        return float(rho), float(theta), float(best.mean())

    def _margin_lines(self, small: np.ndarray) -> tuple[list, list]:
        """Kareyi neredeyse dolduran belgeler için kenar şeridi doğruları.

        Belge ile görüntü kenarı arasında yalnızca ince bir zemin şeridi kaldığında
        morfolojik kapama bu şeridi (özellikle açık renkli, dokulu zeminlerde)
        kağıda benzetir ve Hough en uzun çizgiler arasında tablo çizgilerini
        seçer. Bu yüzden kapanmamış görüntüde, her kenardan içeri doğru ilk
        belirgin koyu → açık basamak bulunur ve bu noktalara doğru oturtulur.
        """
        lum = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0], (5, 5), 0)
        lum = lum.astype(np.float32)
        h, w = lum.shape
        win, rng = 6, np.random.default_rng(0)
        horiz, vert = [], []
        for side in ("top", "bottom", "left", "right"):
            prof = {"top": lum.T, "bottom": lum.T[:, ::-1], "left": lum, "right": lum[:, ::-1]}[side]
            n_lines, length = prof.shape
            depth = int(0.15 * length)
            rows = np.arange(int(0.1 * n_lines), int(0.9 * n_lines), 3)
            cs = np.cumsum(np.pad(prof[rows, :depth + 2 * win + 2], ((0, 0), (1, 0))), axis=1)
            idx = np.arange(win, depth)
            step = (cs[:, idx + 1 + win] - cs[:, idx + 1]) / win - (cs[:, idx] - cs[:, idx - win]) / win
            pts = []
            for r, s in zip(rows, step):
                hits = np.flatnonzero(s >= 25.0)
                if not len(hits):
                    continue
                first = hits[0]
                pos = float(idx[first + int(np.argmax(s[first:first + win]))])
                pts.append({"top": (r, pos), "bottom": (r, h - 1 - pos),
                            "left": (pos, r), "right": (w - 1 - pos, r)}[side])
            if len(pts) < max(2, 0.3 * len(rows)):
                continue
            fit = self._fit_line(np.array(pts, dtype=np.float64), rng)
            if fit is None or fit[2] * len(pts) < 0.4 * len(rows):
                continue
            (horiz if side in ("top", "bottom") else vert).append(fit[:2])
        return horiz, vert

    def _line_candidates(self, small: np.ndarray, closed: np.ndarray, area: int):
        """Hough doğrularından (ve görüntü sınırlarından) dörtgen adaylar.

        Kadraj dışına taşan belgelerde eksik kenarın yerini görüntü sınırı alır.
        """
        h, w = small.shape[:2]
        edge_maps = []
        for src, lo, hi in ((cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 30, 90),
                            (cv2.cvtColor(closed, cv2.COLOR_BGR2GRAY), 10, 30)):
            edge_maps.append(cv2.Canny(cv2.GaussianBlur(src, (5, 5), 0), lo, hi))

        min_len = 0.18 * min(h, w)
        lines = []
        for edges in edge_maps:
            segs = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=min_len, maxLineGap=8)
            if segs is None:
                continue
            for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(np.float64):
                theta = np.arctan2(x2 - x1, -(y2 - y1))
                rho = x1 * np.cos(theta) + y1 * np.sin(theta)
                if rho < 0:
                    rho, theta = -rho, theta + np.pi
                theta = theta % (2 * np.pi)
                length = np.hypot(x2 - x1, y2 - y1)
                for ln in lines:
                    dt = abs((ln[1] - theta + np.pi) % (2 * np.pi) - np.pi)
                    if dt < np.deg2rad(4) and abs(ln[0] - rho) < 10:
                        ln[2] += length
                        break
                else:
                    lines.append([rho, theta, length])

        horiz, vert = [], []
        for rho, theta, length in sorted(lines, key=lambda x: -x[2]):
            nx = abs(np.cos(theta))
            (vert if nx > np.cos(np.deg2rad(40)) else horiz).append((rho, theta))
        horiz, vert = horiz[:6], vert[:6]
        # Kenar şeridi doğruları, zaten listede olan bir doğrunun kopyası değilse eklenir.
        for extra, group in zip(self._margin_lines(small), (horiz, vert)):
            for rho, theta in extra:
                if not any(abs((t - theta + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(3)
                           and abs(r - rho) < 6 for r, t in group):
                    group.append((rho, theta))
        horiz = horiz + [(0.0, np.pi / 2), (h - 1.0, np.pi / 2)]
        vert = vert + [(0.0, 0.0), (w - 1.0, 0.0)]

        cands = []
        margin = 0.03 * max(h, w)
        for ha, hb in itertools.combinations(horiz, 2):
            for va, vb in itertools.combinations(vert, 2):
                pts = [self._intersect(a, b) for a, b in ((ha, va), (ha, vb), (hb, vb), (hb, va))]
                if any(p is None for p in pts):
                    continue
                quad = np.array(pts, dtype=np.float32)
                if (quad[:, 0].min() < -margin or quad[:, 0].max() > w - 1 + margin
                        or quad[:, 1].min() < -margin or quad[:, 1].max() > h - 1 + margin):
                    continue
                quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
                quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
                if cv2.contourArea(quad.reshape(-1, 1, 2)) >= area * self.min_area_ratio:
                    cands.append(quad)
        return cands

    @staticmethod
    def _kmeans_masks(lab: np.ndarray) -> list[np.ndarray]:
        data = lab.reshape(-1, 3).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        masks = []
        for k in (3, 4):
            cv2.setRNGSeed(k)
            _, labels, _ = cv2.kmeans(data, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
            labels = labels.reshape(lab.shape[:2])
            masks.extend((labels == c).astype(np.uint8) * 255 for c in range(k))
        return masks

    def _region_candidates(self, closed: np.ndarray, closed_lab: np.ndarray, area: int):
        """Bölge (maske) tabanlı adaylar; hız için yarım çözünürlükte üretilir."""
        h, w = closed.shape[:2]
        half = cv2.resize(closed, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        half_lab = cv2.resize(closed_lab, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        half_area = half.shape[0] * half.shape[1]
        hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
        channels = [half_lab[:, :, 0], hsv[:, :, 1], half_lab[:, :, 1], half_lab[:, :, 2]]
        masks = []
        for ch in channels:
            blurred = cv2.GaussianBlur(ch, (5, 5), 0)
            _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            masks.extend((mask, cv2.bitwise_not(mask)))
        masks.extend(self._kmeans_masks(half_lab))

        min_area = half_area * self.min_area_ratio
        kernels = {k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in (5, 11, 17)}
        cands = []
        for mask in masks:
            if cv2.countNonZero(mask) < min_area:
                continue
            # Büyüyen açma çekirdekleri, kağıdı arka plandaki benzer renkli
            # lekelere bağlayan ince köprüleri koparır; maske kapaması ise
            # belgeyi enine kesen logo/reklam şeritlerini kapatıp parçaları birleştirir.
            bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernels[17])
            for src, k in ((mask, 5), (mask, 11), (mask, 17), (bridged, 5), (bridged, 11)):
                m = cv2.morphologyEx(src, cv2.MORPH_OPEN, kernels[k])
                _, labels, stats, _ = cv2.connectedComponentsWithStats(m)
                order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
                for lbl in order[:3]:
                    if stats[lbl, cv2.CC_STAT_AREA] < min_area:
                        break
                    comp = (labels == lbl).astype(np.uint8) * 255
                    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        for quad in self._quads_from_contour(max(contours, key=cv2.contourArea)):
                            cands.append(quad * 2.0)
        return cands

    # ------------------------------------------------------------------
    # Aşama 3: Aday puanlama
    # ------------------------------------------------------------------

    @staticmethod
    def _on_border(p: np.ndarray, q: np.ndarray, w: int, h: int, tol: float) -> bool:
        return bool(
            (p[0] <= tol and q[0] <= tol)
            or (p[0] >= w - 1 - tol and q[0] >= w - 1 - tol)
            or (p[1] <= tol and q[1] <= tol)
            or (p[1] >= h - 1 - tol and q[1] >= h - 1 - tol)
        )

    @staticmethod
    def _prepare_scoring(closed_lab: np.ndarray) -> dict:
        lab = closed_lab.astype(np.float32)
        blurred = cv2.GaussianBlur(lab, (5, 5), 0)
        return {
            "lab": lab,
            "gx": cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3),
            "gy": cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3),
        }

    @staticmethod
    def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        return img[ys, xs]

    def _side_support(
        self, ctx: dict, paper: np.ndarray, p: np.ndarray, q: np.ndarray, center: np.ndarray,
        coarse: bool = False,
    ) -> float:
        """Bir kenarın gerçek kağıt sınırı olma kanıtı (0-1).

        - Hizalı gradyan: kenar boyunca gradyan, kenar normaline paralel ve
          mutlak olarak güçlü mü? (yazı/doku rastgele yönlüdür, elenir)
        - Renk ayrımı: içerisi kağıt rengine yakın, dışarısı uzak mı?
        """
        lab = ctx["lab"]
        length = float(np.linalg.norm(q - p))
        n = max(int(length / (12 if coarse else 4)), 6)
        t = np.linspace(0.08, 0.92, n)[:, None]
        pts = p + (q - p) * t
        normal = np.array([-(q[1] - p[1]), q[0] - p[0]], dtype=np.float32) / max(length, 1e-6)
        if np.dot(center - (p + q) / 2, normal) < 0:
            normal = -normal
        tangent = np.array([normal[1], -normal[0]], dtype=np.float32)

        aligned = np.zeros(n, dtype=bool)
        for off in ((-2, 0, 2) if coarse else range(-3, 4)):
            s = pts + normal * off
            gx = self._sample(ctx["gx"], s)
            gy = self._sample(ctx["gy"], s)
            along = np.sqrt(np.sum((gx * normal[0] + gy * normal[1]) ** 2, axis=1))
            across = np.sqrt(np.sum((gx * tangent[0] + gy * tangent[1]) ** 2, axis=1))
            aligned |= (along > 24.0) & (along > 1.5 * across)
        edge_term = float(np.mean(aligned))

        offsets = (7.0,) if coarse else (4.0, 7.0, 10.0)
        gain = np.zeros(n, dtype=np.float32)
        for off in offsets:
            d_in = np.linalg.norm(self._sample(lab, pts + normal * off) - paper, axis=1)
            d_out = np.linalg.norm(self._sample(lab, pts - normal * off) - paper, axis=1)
            gain += np.clip((d_out - d_in) / 15.0, 0.0, 1.0)
        color_term = float(np.mean(gain / len(offsets)))
        return 0.6 * edge_term + 0.4 * color_term

    def _border_continuity(
        self, lab: np.ndarray, paper: np.ndarray, p: np.ndarray, q: np.ndarray, center: np.ndarray
    ) -> float:
        """Görüntü sınırına dayanan kenar: kağıt gerçekten kadrajın dışına mı taşıyor?"""
        length = float(np.linalg.norm(q - p))
        n = max(int(length / 4), 8)
        pts = p + (q - p) * np.linspace(0.08, 0.92, n)[:, None]
        normal = np.array([-(q[1] - p[1]), q[0] - p[0]], dtype=np.float32) / max(length, 1e-6)
        if np.dot(center - (p + q) / 2, normal) < 0:
            normal = -normal
        d_in = np.linalg.norm(self._sample(lab, pts + normal * 6.0) - paper, axis=1)
        return float(np.mean(np.clip(1.0 - d_in / 15.0, 0.0, 1.0)))

    def _score(self, quad: np.ndarray, ctx: dict, coarse: bool = False) -> float:
        lab = ctx["lab"]
        h, w = lab.shape[:2]
        quad = order_corners(quad)
        poly = quad.reshape(-1, 1, 2)
        if not cv2.isContourConvex(poly.astype(np.int32)):
            return -1.0
        area_ratio = cv2.contourArea(poly) / (h * w)
        if area_ratio < self.min_area_ratio or area_ratio > 0.97:
            return -1.0
        tl, tr, br, bl = quad
        side_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        side_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        if min(side_w, side_h) < 10 or max(side_w, side_h) / min(side_w, side_h) > 12:
            return -1.0
        for i in range(4):
            a = quad[i - 1] - quad[i]
            b = quad[(i + 1) % 4] - quad[i]
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
            if abs(cos) > 0.5:
                return -1.0

        # Kağıt rengi: dörtgenin iç bölgesine bilineer yayılmış örnek ızgarasının medyanı.
        u, v = np.meshgrid(np.linspace(0.1, 0.9, 15), np.linspace(0.1, 0.9, 15))
        u, v = u.reshape(-1, 1), v.reshape(-1, 1)
        grid = (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl
        paper = np.median(self._sample(lab, grid), axis=0)
        center = quad.mean(axis=0)

        tol = 0.02 * max(w, h)
        supports, border_sides, outside = [], 0, []
        for i in range(4):
            p, q = quad[i], quad[(i + 1) % 4]
            if self._on_border(p, q, w, h, tol):
                border_sides += 1
                supports.append(0.4 * self._border_continuity(lab, paper, p, q, center))
            else:
                supports.append(self._side_support(ctx, paper, p, q, center, coarse))
                outside.append(self._outside_lightness(lab, p, q, center))
        if border_sides >= 3:
            return -1.0
        score = 0.6 * float(np.mean(supports)) + 0.25 * float(np.min(supports)) + 0.15 * np.sqrt(area_ratio)

        # Kağıt, üzerinde durduğu zeminden neredeyse her zaman açıktır. İçi
        # dışından belirgin biçimde koyu olan dörtgen (perde, koyu dosya, ahşap
        # masa) kağıt değil, kağıdın çevresindeki bir bölgedir. Renkli kağıtlar
        # (pembe makbuz) beyaz örtüden biraz koyu olabildiği için ceza ancak
        # büyük farkta ve içi gerçekten koyuysa başlar.
        if outside:
            darker = float(np.median(np.concatenate(outside))) - float(paper[0])
            if darker > 10.0:
                score *= float(np.clip(1.0 - (darker - 30.0) / 50.0, 0.4, 1.0))
                score *= float(np.clip((paper[0] - 60.0) / 60.0, 0.4, 1.0))
        return score

    def _outside_lightness(
        self, lab: np.ndarray, p: np.ndarray, q: np.ndarray, center: np.ndarray
    ) -> np.ndarray:
        """Kenarın hemen dışındaki şeridin L (aydınlık) değerleri."""
        length = float(np.linalg.norm(q - p))
        pts = p + (q - p) * np.linspace(0.1, 0.9, max(int(length / 8), 6))[:, None]
        normal = np.array([-(q[1] - p[1]), q[0] - p[0]], dtype=np.float32) / max(length, 1e-6)
        if np.dot(center - (p + q) / 2, normal) < 0:
            normal = -normal
        return np.concatenate([self._sample(lab, pts - normal * off)[:, 0] for off in (8.0, 14.0)])

    def _sits_on_paper(self, inner: np.ndarray, outer: np.ndarray, lab: np.ndarray) -> bool:
        """İç dörtgen, dış dörtgenin kağıt yüzeyi üzerine basılmış bir blok mu?

        İki dörtgen arasındaki halka tek tip bir kağıt rengi olmalı ve iç bloktan
        belirgin biçimde açık olmalıdır: reklam/tablo/logo mürekkep baskıdır ve
        üzerinde durduğu kağıttan koyudur. Belgenin yanındaki masa veya duvar ise
        belgeden koyu olduğundan bu testi geçemez.
        """
        def grid_of(quad: np.ndarray, n: int, lo: float = 0.04) -> np.ndarray:
            tl, tr, br, bl = order_corners(quad)
            u, v = np.meshgrid(np.linspace(lo, 1 - lo, n), np.linspace(lo, 1 - lo, n))
            u, v = u.reshape(-1, 1), v.reshape(-1, 1)
            return (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl

        poly = inner.reshape(-1, 1, 2)
        ring = np.array([p for p in grid_of(outer, 30)
                         if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True) < -4])
        if len(ring) < 20:
            return False
        colors = self._sample(lab, ring)
        inner_colors = self._sample(lab, grid_of(inner, 15, 0.1))
        # Halkanın çoğu iç dörtgenle aynı kağıt rengindeyse iç dörtgen kağıdın
        # bir parçasıdır (katlanma çizgisinde veya barkod şeridinde kesilmiş
        # yarım belge). Halkada barkod/QR blokları kaldığından oran düşük tutulur;
        # renk eşiği ise sıkıdır: kağıda benzeyen soluk duvar bu testi geçemez.
        inner_paper = np.median(inner_colors, axis=0)
        if float(np.mean(np.linalg.norm(colors - inner_paper, axis=1) < 10.0)) >= 0.3:
            return True
        paper = np.median(colors, axis=0)
        if float(np.mean(np.linalg.norm(colors - paper, axis=1) < 20.0)) < 0.8:
            return False
        return paper[0] >= float(np.median(inner_colors[:, 0])) + 15.0

    # ------------------------------------------------------------------
    # Genel API
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> dict:
        """Belgenin dört köşesini bulur; güvenilir sınır yoksa tam kareyi döner.

        ``score`` döndürülen dörtgenin kendi puanıdır. Tam kareye düşüldüğünde ise
        eşiği geçemeyen en iyi adayın puanıdır.
        """
        image = ensure_bgr(image)
        if min(image.shape[:2]) < self.MIN_SIDE:
            raise ValueError(
                f"Görüntü çok küçük: {image.shape[1]}x{image.shape[0]} piksel "
                f"(her kenar en az {self.MIN_SIDE} olmalı)"
            )
        small, scale = resize_with_aspect(image, self.max_dim)
        h, w = small.shape[:2]
        area = h * w

        closed = self._apply_morphological_closing(small)
        closed_lab = cv2.cvtColor(closed, cv2.COLOR_BGR2LAB)
        ctx = self._prepare_scoring(closed_lab)

        cands = (self._edge_candidates(closed, closed_lab, area)
                 + self._region_candidates(closed, closed_lab, area)
                 + self._line_candidates(small, closed, area))

        unique = {}
        for quad in cands:
            quad = order_corners(quad)
            unique.setdefault(tuple(np.round(quad / 4).astype(int).ravel()), quad)

        # İki aşamalı puanlama: seyrek örneklemeyle eleme, en iyi 30 adaya tam puan.
        coarse = sorted(unique.values(), key=lambda qd: -self._score(qd, ctx, coarse=True))
        scored = [(self._score(qd, ctx), qd) for qd in coarse[:30]]
        scored = [(s, qd) for s, qd in scored if s > 0]
        best_quad, best_score, quad_score = None, -1.0, -1.0
        if scored:
            best_score, best_quad = max(scored, key=lambda x: x[0])
            # Belge içindeki bloklar (reklam, tablo, logo) da güçlü dörtgenlerdir;
            # en iyi adayı kapsayan ve yakın puanlı daha büyük aday belgenin dış sınırıdır.
            # Kural adım adım tekrarlanır: birkaç kez katlanmış uzun bir makbuzda her
            # katlanma çizgisi ayrı bir kenar gibi göründüğünden dış sınıra tek adımda varılamaz.
            # İlk adımdan sonra dış aday tek başına da belge sayılacak puanda olmalıdır.
            inner_quad, inner_score = best_quad, best_score
            for step in range(3):
                min_score = 0.7 * inner_score
                if step:
                    min_score = max(min_score, self.full_frame_score)
                inner_area = cv2.contourArea(inner_quad.reshape(-1, 1, 2))
                outer = []
                for s, qd in scored:
                    poly = qd.reshape(-1, 1, 2)
                    if s < min_score or cv2.contourArea(poly) <= inner_area * 1.15:
                        continue
                    overlap, _ = cv2.intersectConvexConvex(inner_quad.reshape(-1, 1, 2), poly)
                    if overlap >= 0.9 * inner_area and self._sits_on_paper(inner_quad, qd, ctx["lab"]):
                        outer.append((s, qd))
                if not outer:
                    break
                inner_score, inner_quad = max(outer, key=lambda x: x[0])
            best_quad, quad_score = inner_quad, inner_score

        full_frame = best_quad is None or best_score < self.full_frame_score
        if full_frame:
            corners_small = np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
            )
        else:
            corners_small = order_corners(best_quad)
            corners_small[:, 0] = np.clip(corners_small[:, 0], 0, w - 1)
            corners_small[:, 1] = np.clip(corners_small[:, 1], 0, h - 1)

        return {
            "corners": corners_small / scale,
            "corners_small": corners_small,
            "closed_gray": cv2.cvtColor(closed, cv2.COLOR_BGR2GRAY),
            "small_image": small,
            "scale": scale,
            "fallback_used": full_frame,
            "score": best_score if full_frame else quad_score,
        }
