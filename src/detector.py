import itertools

import cv2
import numpy as np

from .utils import ensure_bgr, goruntu_kucultme, kose_siralama


class DocumentDetector:
    """Morfolojik kapama + aday dörtgen puanlama ile belge köşe tespiti.

    1. Görüntü küçültülür ve renkli morfolojik kapama ile yazılar silinir;
       geriye kağıdın düz yüzeyi ve gerçek sınırları kalır.
    2. Üç kaynaktan dörtgen adaylar üretilir: Canny konturları, bölge
       maskeleri (Otsu + K-means) ve doğrular (Hough, kenar şeritleri ve
       kenar eğrilerinin düz parçaları). Görüntü sınırları da doğru
       sayıldığından kadraj dışına taşan belgeler de aday olur.
    3. Her aday, kenarları boyunca hizalı gradyan ve iç/dış renk ayrımı
       ile puanlanır; en iyi adayların kenarları çevredeki en güçlü geçişe
       yeniden oturtulur. Belge içindeki baskı blokları (reklam, tablo) ve
       katlanma çizgisiyle bölünmüş parçalar tanınır, dış sınır tercih edilir.
       Hiçbir aday yeterince güçlü değilse fotoğraf kırpılmaz, tam kare döner.
    4. Seçilen dörtgenin kenarları kaydırılarak denenir ve kapanmamış
       görüntüdeki gerçek kenara oturtulur.
    """

    MIN_SIDE = 32  # Bundan küçük görüntüde belge kenarı aranacak kadar piksel yoktur.

    def __init__(
        self,
        close_kernel_size: int = 15,
        canny_low: int = 20,
        canny_high: int = 80,
        max_dim: int = 600,
        min_area_ratio: float = 0.05,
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

    def morfolojik_kapama(self, image: np.ndarray) -> np.ndarray:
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

    def kenar_adaylari(self, image: np.ndarray, lab: np.ndarray, area: int):
        """Canny konturlarından adaylar.

        Kapanmış görüntüde yazılar silindiği için kağıdın sınırı öne çıkar; ancak
        kapama, zeminin ince koyu aralıklarını da doldurup kağıdı yanındaki nesneye
        yapıştırabilir. Bu yüzden aynı arama kapanmamış görüntüde de yapılır.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        channels = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), lab[:, :, 1], lab[:, :, 2], hsv[:, :, 1]]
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
    def _line_through(p: np.ndarray, q: np.ndarray) -> tuple[float, float]:
        """İki noktadan geçen doğruyu (rho, theta) olarak verir; rho negatif olmaz."""
        theta = float(np.arctan2(q[0] - p[0], -(q[1] - p[1])))
        rho = float(p[0] * np.cos(theta) + p[1] * np.sin(theta))
        if rho < 0:
            rho, theta = -rho, theta + np.pi
        return rho, theta % (2 * np.pi)

    @staticmethod
    def _angle_gap(t1: float, t2: float) -> float:
        return abs((t1 - t2 + np.pi) % (2 * np.pi) - np.pi)

    @staticmethod
    def _intersections(lines1: list, lines2: list) -> np.ndarray:
        """Her (doğru1, doğru2) çiftinin kesişimi, ``(n1, n2, 2)``; paralel çiftler NaN olur."""
        (r1, t1), (r2, t2) = (np.array(ln, dtype=np.float64).T for ln in (lines1, lines2))
        r1, t1 = r1[:, None], t1[:, None]
        det = np.cos(t1) * np.sin(t2) - np.sin(t1) * np.cos(t2)
        det = np.where(np.abs(det) < 1e-6, np.nan, det)
        return np.stack([(r1 * np.sin(t2) - np.sin(t1) * r2) / det,
                         (np.cos(t1) * r2 - r1 * np.cos(t2)) / det], axis=-1)

    def _merge_lines(self, segments, max_angle: float, max_rho: float) -> tuple[list, list]:
        """Aynı doğru üzerindeki parçaları birleştirir; uzunluğa göre sıralı (yatay, dikey) döner."""
        lines = []
        for p, q in segments:
            rho, theta = self._line_through(p, q)
            length = float(np.hypot(*(q - p)))
            for ln in lines:
                if self._angle_gap(ln[1], theta) < np.deg2rad(max_angle) and abs(ln[0] - rho) < max_rho:
                    ln[2] += length
                    break
            else:
                lines.append([rho, theta, length])
        horiz, vert = [], []
        for rho, theta, _ in sorted(lines, key=lambda x: -x[2]):
            (vert if abs(np.cos(theta)) > np.cos(np.deg2rad(40)) else horiz).append((rho, theta))
        return horiz, vert

    def _quads_from_lines(self, horiz: list, vert: list, shape: tuple) -> np.ndarray:
        """İki yatay ve iki dikey doğrunun bütün birleşimlerinden dörtgenler, ``(n, 4, 2)``.

        Görüntü sınırları da doğru sayılır: kadraj dışına taşan belgelerde eksik
        kenarın yerini sınır alır.
        """
        h, w = shape[:2]
        horiz = horiz + [(0.0, np.pi / 2), (h - 1.0, np.pi / 2)]
        vert = vert + [(0.0, 0.0), (w - 1.0, 0.0)]
        points = self._intersections(horiz, vert)
        rows = np.array(list(itertools.combinations(range(len(horiz)), 2)))
        cols = np.array(list(itertools.combinations(range(len(vert)), 2)))
        (a, b), (c, d) = np.repeat(rows, len(cols), axis=0).T, np.tile(cols, (len(rows), 1)).T
        quads = np.stack([points[a, c], points[a, d], points[b, d], points[b, c]], axis=1)
        x, y = quads[..., 0], quads[..., 1]
        margin = 0.03 * max(h, w)
        with np.errstate(invalid="ignore"):
            inside = ((x > -margin) & (x < w - 1 + margin) & (y > -margin) & (y < h - 1 + margin)).all(axis=1)
        quads = np.clip(quads[inside], 0, [w - 1, h - 1])
        x, y = quads[..., 0], quads[..., 1]
        areas = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))
        return quads[areas >= h * w * self.min_area_ratio].astype(np.float32)

    @staticmethod
    def _fit_line(pts: np.ndarray, tol: float):
        """RANSAC ile doğru oturtur; (rho, theta, iç nokta sayısı) döner.

        Hafif kıvrık kağıt kenarı tam düz olmadığından son doğru iç noktalara Huber
        kaybıyla oturtulur: kenarın ortalamasını izler. Tohum sabit olduğundan aynı
        görüntü her zaman aynı sonucu verir.
        """
        pairs = np.random.default_rng(0).integers(0, len(pts), (80, 2))
        a, d = pts[pairs[:, 0]], pts[pairs[:, 1]] - pts[pairs[:, 0]]
        norm = np.hypot(d[:, 0], d[:, 1])
        a, d, norm = a[norm > 1e-6], d[norm > 1e-6], norm[norm > 1e-6]
        if not len(d):
            return None
        dist = np.abs((pts[None, :, 0] - a[:, :1]) * -d[:, 1:] + (pts[None, :, 1] - a[:, 1:]) * d[:, :1])
        inliers = dist < tol * norm[:, None]
        best = inliers[int(np.argmax(inliers.sum(axis=1)))]
        vx, vy, x0, y0 = cv2.fitLine(pts[best].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        origin = np.array([x0, y0], dtype=np.float64)
        rho, theta = DocumentDetector._line_through(origin, origin + (vx, vy))
        return rho, theta, int(best.sum())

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
        win = 6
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
            fit = self._fit_line(np.array(pts, dtype=np.float64), tol=4.0)
            if fit is None or fit[2] < 0.4 * len(rows):
                continue
            (horiz if side in ("top", "bottom") else vert).append(fit[:2])
        return horiz, vert

    def dogru_adaylari(self, small: np.ndarray, closed: np.ndarray):
        """Hough doğrularından dörtgen adaylar."""
        h, w = small.shape[:2]
        segments = []
        for src, lo, hi in ((small, 30, 90), (closed, 10, 30)):
            edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), (5, 5), 0), lo, hi)
            found = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=0.18 * min(h, w), maxLineGap=8)
            if found is not None:
                segments.extend(found.reshape(-1, 2, 2).astype(np.float64))
        horiz, vert = (group[:6] for group in self._merge_lines(segments, max_angle=4, max_rho=10))
        # Kenar şeridi doğruları, zaten listede olan bir doğrunun kopyası değilse eklenir.
        for extra, group in zip(self._margin_lines(small), (horiz, vert)):
            for rho, theta in extra:
                if not any(self._angle_gap(t, theta) < np.deg2rad(3) and abs(r - rho) < 6 for r, t in group):
                    group.append((rho, theta))
        return list(self._quads_from_lines(horiz, vert, small.shape))

    def egri_adaylari(self, small: np.ndarray, keep: int = 120):
        """Kenar eğrilerinin düz parçalarından dörtgen adaylar.

        Hough yalnızca tam düz ve uzun çizgileri bulur. Hafif bombeli, kısmen
        parmakla örtülü veya kısa kenarlarda ise kenar eğrisi izlenip kırık çizgiye
        indirgenir ve parçaları doğru sayılır. Çok sayıda birleşim çıktığından
        yalnızca kenarları gerçekten kenar piksellerine oturan dörtgenler tutulur.
        """
        h, w = small.shape[:2]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 90)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        min_len, segments = 0.1 * min(h, w), []
        for cnt in contours:
            if len(cnt) >= min_len:
                pts = cv2.approxPolyDP(cnt, 3.0, False).reshape(-1, 2).astype(np.float64)
                segments.extend((p, q) for p, q in zip(pts[:-1], pts[1:]) if np.hypot(*(q - p)) >= min_len)
        horiz, vert = self._merge_lines(segments, max_angle=3, max_rho=5)
        quads = self._quads_from_lines(horiz[:12], vert[:12], small.shape)
        if len(quads) <= keep:
            return list(quads)
        near_edge = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
        t = np.linspace(0.04, 0.96, 24)[:, None]
        points = quads[:, :, None] + (np.roll(quads, -1, axis=1) - quads)[:, :, None] * t
        covered = self._sample(near_edge, points).mean(axis=-1)
        return list(quads[np.argsort(-(covered.mean(axis=1) + 0.5 * covered.min(axis=1)))[:keep]])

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

    def bolge_adaylari(self, closed: np.ndarray, closed_lab: np.ndarray, area: int):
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
    def _gradients(lab: np.ndarray) -> dict:
        lab = lab.astype(np.float32)
        blurred = cv2.GaussianBlur(lab, (5, 5), 0)
        return {
            "lab": lab,
            "gx": cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3),
            "gy": cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3),
        }

    def _prepare_scoring(self, small: np.ndarray, closed: np.ndarray) -> dict:
        """Puanlamada kullanılan LAB görüntüleri ve gradyanlar.

        Puan kapanmış görüntüden hesaplanır (yazılar kenar sanılmaz); kapanmamış
        olan (``raw``) kenarın tam yerini bulmak ve sınıra yakın kenarlar içindir.
        """
        return {**self._gradients(cv2.cvtColor(closed, cv2.COLOR_BGR2LAB)),
                "raw": self._gradients(cv2.cvtColor(small, cv2.COLOR_BGR2LAB))}

    @staticmethod
    def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """``pts`` (..., 2) noktalarındaki piksel değerleri; dışarı taşan nokta sınıra çekilir."""
        h, w = img.shape[:2]
        xs = np.clip(np.rint(pts[..., 0]).astype(np.intp), 0, w - 1)
        ys = np.clip(np.rint(pts[..., 1]).astype(np.intp), 0, h - 1)
        return img[ys, xs]

    @staticmethod
    def _grid(quad: np.ndarray, n: int, margin: float) -> np.ndarray:
        """Dörtgenin içine bilineer yayılmış n × n örnek noktası."""
        tl, tr, br, bl = quad
        u, v = np.meshgrid(np.linspace(margin, 1 - margin, n), np.linspace(margin, 1 - margin, n))
        u, v = u.reshape(-1, 1), v.reshape(-1, 1)
        return (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl

    @staticmethod
    def _inward_normal(p: np.ndarray, q: np.ndarray, center: np.ndarray) -> np.ndarray:
        """Kenarın, dörtgenin içine bakan birim normali."""
        normal = np.array([p[1] - q[1], q[0] - p[0]], dtype=np.float32)
        normal /= max(float(np.hypot(*normal)), 1e-6)
        return -normal if np.dot(center - (p + q) / 2, normal) < 0 else normal

    def kenar_puanlama(
        self, grad: dict, paper: np.ndarray, p: np.ndarray, q: np.ndarray, center: np.ndarray,
        coarse: bool = False,
    ) -> float:
        """Bir kenarın gerçek kağıt sınırı olma kanıtı (0-1).

        - Hizalı gradyan: kenar boyunca gradyan, kenar normaline paralel ve
          mutlak olarak güçlü mü? (yazı/doku rastgele yönlüdür, elenir)
        - Renk ayrımı: içerisi kağıt rengine yakın, dışarısı uzak mı?
        """
        lab = grad["lab"]
        n = max(int(np.linalg.norm(q - p) / (12 if coarse else 4)), 6)
        pts = p + (q - p) * np.linspace(0.08, 0.92, n)[:, None]
        normal = self._inward_normal(p, q, center)

        near = pts + normal * np.arange(-2 if coarse else -3, 4, 2 if coarse else 1)[:, None, None]
        gx, gy = self._sample(grad["gx"], near), self._sample(grad["gy"], near)
        along = np.sum((gx * normal[0] + gy * normal[1]) ** 2, axis=-1)
        across = np.sum((gx * normal[1] - gy * normal[0]) ** 2, axis=-1)
        edge_term = float(((along > 24.0 ** 2) & (along > 1.5 ** 2 * across)).any(axis=0).mean())

        step = normal * np.array((7.0,) if coarse else (4.0, 7.0, 10.0))[:, None, None]
        d_in = np.linalg.norm(self._sample(lab, pts + step) - paper, axis=-1)
        d_out = np.linalg.norm(self._sample(lab, pts - step) - paper, axis=-1)
        color_term = float(np.clip((d_out - d_in) / 15.0, 0.0, 1.0).mean())
        return 0.6 * edge_term + 0.4 * color_term

    def _clipped_side_support(
        self, grad: dict, closed_lab: np.ndarray, paper: np.ndarray, p: np.ndarray, q: np.ndarray,
        center: np.ndarray, coarse: bool,
    ) -> float:
        """Bir kısmı kadraj sınırına dayanan kenarın kanıtı.

        Eğik duran belgenin kenarı görüntü sınırında başlayıp içeri girebilir. Sınıra
        dayanan kısımda bakılacak bir "dışarısı" yoktur; o kısım kağıdın sınıra kadar
        sürmesine, kalan kısım normal kenar kanıtına göre puanlanır.
        """
        h, w = closed_lab.shape[:2]
        normal = self._inward_normal(p, q, center)
        t = np.linspace(0.08, 0.92, max(int(np.linalg.norm(q - p) / 12), 6))
        pts = p + (q - p) * t[:, None]
        beyond = pts - normal * 5.0
        cut = ((beyond < 0) | (beyond > (w - 1, h - 1))).any(axis=1)
        share = float(cut.mean())
        if share < 0.15:
            return self.kenar_puanlama(grad, paper, p, q, center, coarse)
        dist = np.linalg.norm(self._sample(closed_lab, pts[cut] + normal * 6.0) - paper, axis=1)
        continues = 0.4 * float(np.clip(1.0 - (dist - 5.0) / 20.0, 0.0, 1.0).mean())
        if share > 0.85:
            return continues
        free = t[~cut]
        a, b = (np.float32(p + (q - p) * x) for x in (max(free[0] - 0.08, 0.0), min(free[-1] + 0.08, 1.0)))
        return share * continues + (1 - share) * self.kenar_puanlama(grad, paper, a, b, center, coarse)

    def _border_continuity(
        self, lab: np.ndarray, paper: np.ndarray, p: np.ndarray, q: np.ndarray, center: np.ndarray
    ) -> float:
        """Görüntü sınırına dayanan kenar: kağıt gerçekten kadrajın dışına mı taşıyor?"""
        n = max(int(np.linalg.norm(q - p) / 4), 8)
        pts = p + (q - p) * np.linspace(0.08, 0.92, n)[:, None]
        inside = pts + self._inward_normal(p, q, center) * 6.0
        d_in = np.linalg.norm(self._sample(lab, inside) - paper, axis=1)
        return float(np.mean(np.clip(1.0 - d_in / 15.0, 0.0, 1.0)))

    def dort_kenar_puanlama(self, quad: np.ndarray, paper: np.ndarray, ctx: dict, coarse: bool = False):
        """Dört kenarın kanıtı ve hangilerinin görüntü sınırı sayıldığı."""
        lab = ctx["lab"]
        h, w = lab.shape[:2]
        center = quad.mean(axis=0)
        supports, on_border = [], []
        for i in range(4):
            p, q = quad[i], quad[(i + 1) % 4]
            near_border = self._on_border(p, q, w, h, max(0.02 * max(w, h), 5.0))
            support = 0.0
            if not near_border or not self._on_border(p, q, w, h, 3.0):
                # Sınırla kağıt arasında ince bir zemin şeridi kaldığında kapama bu
                # şeridi doldurur; böyle kenarların kanıtı kapanmamış görüntüdedir.
                grad = ctx["raw"] if near_border else ctx
                support = self._clipped_side_support(grad, lab, paper, p, q, center, coarse)
            if near_border:
                continues = 0.4 * self._border_continuity(lab, paper, p, q, center)
                near_border = support <= max(continues, 0.3)
                support = continues if near_border else support
            supports.append(support)
            on_border.append(near_border)
        return supports, on_border

    def aday_puanlama(self, quad: np.ndarray, ctx: dict, coarse: bool = False) -> float:
        lab = ctx["lab"]
        h, w = lab.shape[:2]
        quad = kose_siralama(quad)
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

        # Kağıt rengi: dörtgenin iç bölgesine yayılmış örnek ızgarasının medyanı.
        paper = np.median(self._sample(lab, self._grid(quad, 15, 0.1)), axis=0)
        supports, on_border = self.dort_kenar_puanlama(quad, paper, ctx, coarse)
        if sum(on_border) >= 3:
            return -1.0
        score = 0.6 * float(np.mean(supports)) + 0.25 * float(np.min(supports)) + 0.15 * np.sqrt(area_ratio)

        # Kağıt, üzerinde durduğu zeminden neredeyse her zaman açıktır. İçi
        # dışından belirgin biçimde koyu olan dörtgen (perde, koyu dosya, ahşap
        # masa) kağıt değil, kağıdın çevresindeki bir bölgedir. Renkli kağıtlar
        # (pembe makbuz) beyaz örtüden biraz koyu olabildiği için ceza ancak
        # büyük farkta ve içi gerçekten koyuysa başlar.
        center = quad.mean(axis=0)
        outside = [self._outside_lightness(lab, quad[i], quad[(i + 1) % 4], center)
                   for i in range(4) if not on_border[i]]
        darker = float(np.median(np.concatenate(outside))) - float(paper[0])
        if darker > 10.0:
            score *= float(np.clip(1.0 - (darker - 30.0) / 50.0, 0.4, 1.0))
            score *= float(np.clip((paper[0] - 60.0) / 60.0, 0.4, 1.0))
        return score

    def _outside_lightness(
        self, lab: np.ndarray, p: np.ndarray, q: np.ndarray, center: np.ndarray
    ) -> np.ndarray:
        """Kenarın hemen dışındaki şeridin L (aydınlık) değerleri."""
        n = max(int(np.linalg.norm(q - p) / 8), 6)
        pts = p + (q - p) * np.linspace(0.1, 0.9, n)[:, None]
        normal = self._inward_normal(p, q, center)
        return self._sample(lab, pts - normal * np.array((8.0, 14.0))[:, None, None])[..., 0].ravel()

    # ------------------------------------------------------------------
    # Aşama 4: Kenarları yerine oturtma
    # ------------------------------------------------------------------

    def _side_lines(self, quad: np.ndarray) -> list:
        return [self._line_through(quad[i], quad[(i + 1) % 4]) for i in range(4)]

    def _quad_of(self, lines: list, shape: tuple, margin: float) -> np.ndarray | None:
        """Üst, sağ, alt, sol doğrularının kesişimlerinden dörtgen; kadrajdan taşıyorsa ``None``."""
        h, w = shape[:2]
        points = self._intersections(lines, lines)
        quad = np.float32([points[i - 1, i] for i in range(4)])
        limit = np.float32([w - 1, h - 1])
        if not np.isfinite(quad).all() or (quad < -margin).any() or (quad > limit + margin).any():
            return None
        return np.clip(quad, 0, limit)

    def kenar_oturtma(self, quad: np.ndarray, grad: dict) -> np.ndarray:
        """Her kenarı, 14 piksel yakınındaki en güçlü geçişe yeniden oturtur."""
        quad = kose_siralama(quad)
        gx, gy = grad["gx"], grad["gy"]
        h, w = gx.shape[:2]
        lines = self._side_lines(quad)
        t, offsets = np.linspace(0.04, 0.96, 48)[:, None], np.arange(-14, 15)
        for i in range(4):
            p, q = quad[i], quad[(i + 1) % 4]
            if self._on_border(p, q, w, h, 0.02 * max(w, h)) or np.linalg.norm(q - p) < 20:
                continue
            normal = self._inward_normal(p, q, quad.mean(axis=0))
            near = (p + (q - p) * t)[:, None] + normal * offsets[:, None]
            strength = np.sum((self._sample(gx, near) * normal[0] + self._sample(gy, near) * normal[1]) ** 2, axis=-1)
            strength[((near < 0) | (near > (w - 1, h - 1))).any(axis=-1)] = 0.0
            best = strength.argmax(axis=1)
            strong = strength.max(axis=1) > 24.0 ** 2
            if strong.sum() < 12:
                continue
            fit = self._fit_line(near[np.arange(len(near)), best][strong], tol=2.5)
            if fit is not None and fit[2] >= 10:
                lines[i] = fit[:2]
        moved = self._quad_of(lines, (h, w), margin=40.0)
        return quad if moved is None or np.abs(moved - quad).max() > 40 else moved

    def aday_iyilestirme(self, quad: np.ndarray, score: float, ctx: dict) -> tuple[float, np.ndarray]:
        """Kenar oturtmayı puan yükseldiği sürece (en çok üç kez) yineler."""
        for _ in range(3):
            moved = self.kenar_oturtma(quad, ctx)
            moved_score = self.aday_puanlama(moved, ctx)
            if moved_score <= score + 1e-3:
                break
            quad, score = moved, moved_score
        return score, quad

    def _extended_to_border(self, quad: np.ndarray, shape: tuple) -> list[np.ndarray]:
        """Bir kenarı en yakın görüntü sınırına taşınmış türevler.

        Kadraj dışına taşan belgede sayfa içindeki bir çizgi (koçan, katlanma) kenar
        sanılabilir; gerçek kenar ise sınırın kendisidir.
        """
        h, w = shape[:2]
        borders = [(0.0, np.pi / 2), (w - 1.0, 0.0), (h - 1.0, np.pi / 2), (0.0, 0.0)]  # üst, sağ, alt, sol
        lines, out = self._side_lines(quad), []
        for i in range(4):
            axis = (i + 1) % 2
            middle = float((quad[i] + quad[(i + 1) % 4])[axis] / 2)
            if 3.0 <= abs(middle - borders[i][0]) <= 0.3 * (w, h)[axis]:
                moved = self._quad_of(lines[:i] + [borders[i]] + lines[i + 1:], shape, margin=2.0)
                if moved is not None:
                    out.append(moved)
        return out

    def _slide_sides(self, quad: np.ndarray, score: float, ctx: dict) -> np.ndarray:
        """Kenarları komşu kenarlar boyunca büyükten küçüğe adımlarla kaydırıp puanı yükseltir."""
        h, w = ctx["lab"].shape[:2]
        quad = kose_siralama(quad)
        for step in (24.0, 12.0, 6.0, 3.0):
            for i in range(4):
                j = (i + 1) % 4
                if self._on_border(quad[i], quad[j], w, h, 3.0):
                    continue
                along = np.stack([quad[i] - quad[i - 1], quad[j] - quad[(i + 2) % 4]])
                along *= step / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-6)
                base = quad
                for move in ((1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)):
                    trial = base.copy()
                    trial[[i, j]] = np.clip(base[[i, j]] + along * np.float32(move)[:, None], 0, (w - 1, h - 1))
                    trial_score = self.aday_puanlama(trial, ctx)
                    if trial_score > score + 5e-3:
                        quad, score = trial, trial_score
        return quad

    def _raw_support(self, quad: np.ndarray, ctx: dict) -> float:
        """Kenarların kapanmamış görüntüdeki ortalama kanıtı."""
        h, w = ctx["lab"].shape[:2]
        paper = np.median(self._sample(ctx["lab"], self._grid(quad, 11, 0.1)), axis=0)
        sides = [(quad[i], quad[(i + 1) % 4]) for i in range(4)]
        supports = [self.kenar_puanlama(ctx["raw"], paper, p, q, quad.mean(axis=0))
                    for p, q in sides if not self._on_border(p, q, w, h, 3.0)]
        return float(np.mean(supports)) if supports else 0.0

    def son_duzeltme(self, quad: np.ndarray, ctx: dict) -> np.ndarray:
        """Seçilen dörtgeni kapanmamış görüntüdeki kenarlara oturtur.

        Kapama köşeleri yuvarlar ve kenarı birkaç piksel kaydırır; kenarın tam yeri
        kapanmamış görüntüdedir.
        """
        quad = kose_siralama(quad)
        support, min_score = self._raw_support(quad, ctx), self.aday_puanlama(quad, ctx) - 0.05
        for _ in range(2):
            moved = self.kenar_oturtma(quad, ctx["raw"])
            moved_support = self._raw_support(moved, ctx)
            if moved_support <= support + 5e-3 or self.aday_puanlama(moved, ctx) < min_score:
                break
            quad, support = moved, moved_support
        return quad

    # ------------------------------------------------------------------
    # Aşama 5: Belgenin dış sınırını seçme
    # ------------------------------------------------------------------

    def _sits_on_paper(self, inner: np.ndarray, outer: np.ndarray, lab: np.ndarray) -> bool:
        """İç dörtgen, dış dörtgenin kağıt yüzeyi üzerine basılmış bir blok mu?

        İki dörtgen arasındaki halka tek tip bir kağıt rengi olmalı ve iç bloktan
        belirgin biçimde açık olmalıdır: reklam/tablo/logo mürekkep baskıdır ve
        üzerinde durduğu kağıttan koyudur. Belgenin yanındaki masa veya duvar ise
        belgeden koyu olduğundan bu testi geçemez.
        """
        poly = inner.reshape(-1, 1, 2)
        ring = np.array([p for p in self._grid(kose_siralama(outer), 30, 0.04)
                         if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True) < -4])
        if len(ring) < 20:
            return False
        colors = self._sample(lab, ring)
        inner_colors = self._sample(lab, self._grid(kose_siralama(inner), 15, 0.1))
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

    def _sides_continue(self, inner: np.ndarray, outer: np.ndarray, ctx: dict) -> bool:
        """İç dörtgenin karşılıklı iki kenarı, dış dörtgene kadar dümdüz sürüyor mu?

        Katlanma çizgisi, renkli baskı bandı veya gölge sınırı sayfayı bölüp tek
        parçasını kusursuz bir dörtgen gibi gösterebilir. Ancak kağıdın yan kenarları
        bölünme yerinde bitmez; devam ediyorlarsa belge de devam ediyordur. Sayfanın
        ortasındaki bir tablo veya reklamın kenarları ise kağıdınkiyle çakışmaz.
        """
        inner, outer = kose_siralama(inner), kose_siralama(outer)
        lab, center = ctx["lab"], outer.mean(axis=0)
        h, w = lab.shape[:2]
        paper = np.median(self._sample(lab, self._grid(outer, 15, 0.1)), axis=0)
        supports, on_border = self.dort_kenar_puanlama(outer, paper, ctx)
        for i in (0, 1):
            shared = []
            for k in (i, i + 2):
                rho, theta = self._line_through(outer[k], outer[(k + 1) % 4])
                gap = np.abs(inner[[k, (k + 1) % 4]] @ (np.cos(theta), np.sin(theta)) - rho).max()
                shared.append(gap < 0.015 * max(h, w) and not on_border[k])
            if not all(shared):
                continue
            # Ortak olmayan iki kenarın dışarı kaydığı yerde yan kenarlar sürüyor mu?
            grown = []
            for free in (i + 1, (i + 3) % 4):
                far, near = outer[[free, (free + 1) % 4]], inner[[free, (free + 1) % 4]]
                if np.linalg.norm(far - near, axis=1).max() < 12:
                    continue
                strip = near + (far - near) * np.array((0.3, 0.5, 0.7))[:, None, None]
                strip = strip[:, :1] + (strip[:, 1:] - strip[:, :1]) * np.linspace(0.1, 0.9, 20)[:, None]
                color = np.median(self._sample(lab, strip).reshape(-1, 3), axis=0)
                sides = [self.kenar_puanlama(ctx, color, a, b, center) for a, b in zip(near, far)]
                grown.append(min(sides) >= 0.6 and (on_border[free] or supports[free] >= 0.45))
            if grown and all(grown):
                return True
        return False

    def dis_sinir_secme(self, scored: list, ctx: dict) -> tuple[float, np.ndarray]:
        """En iyi adaydan başlayıp belgenin dış sınırına ulaşır.

        Belge içindeki bloklar (reklam, tablo, logo) ve katlanma çizgisiyle bölünmüş
        sayfa parçaları da güçlü dörtgenlerdir. En iyi adayı kapsayan daha büyük aday,
        iç dörtgen onun kağıdına basılmış bir bloksa ya da yan kenarları ona kadar
        sürüyorsa belgenin dış sınırıdır. Kural adım adım tekrarlanır: birkaç kez katlanmış uzun bir makbuzda her katlanma
        çizgisi ayrı bir kenar gibi göründüğünden dış sınıra tek adımda varılamaz.
        İlk adımdan sonra dış aday tek başına da belge sayılacak puanda olmalıdır.
        """
        score, quad = max(scored, key=lambda x: x[0])
        for step in range(3):
            floor = self.full_frame_score if step else 0.0
            area = cv2.contourArea(quad.reshape(-1, 1, 2))
            outer = []
            for s, qd in scored:
                poly = qd.reshape(-1, 1, 2)
                if s < max(0.5 * score, floor) or cv2.contourArea(poly) <= area * 1.15:
                    continue
                overlap, _ = cv2.intersectConvexConvex(quad.reshape(-1, 1, 2), poly)
                if overlap < 0.9 * area:
                    continue
                printed = s >= 0.7 * score and self._sits_on_paper(quad, qd, ctx["lab"])
                if printed or self._sides_continue(quad, qd, ctx):
                    outer.append((s, qd))
            if not outer:
                break
            score, quad = max(outer, key=lambda x: x[0])
        return score, quad

    # ------------------------------------------------------------------
    # Genel API
    # ------------------------------------------------------------------

    def aday_uretme(self, small: np.ndarray, closed: np.ndarray) -> list[np.ndarray]:
        """Bütün kaynakların adayları; neredeyse aynı olanlar tekilleştirilir."""
        area = small.shape[0] * small.shape[1]
        small_lab, closed_lab = (cv2.cvtColor(im, cv2.COLOR_BGR2LAB) for im in (small, closed))
        unique = {}
        for quad in (self.kenar_adaylari(closed, closed_lab, area)
                     + self.bolge_adaylari(closed, closed_lab, area)
                     + self.dogru_adaylari(small, closed)
                     + self.kenar_adaylari(small, small_lab, area)
                     + self.egri_adaylari(small)):
            quad = kose_siralama(quad)
            unique.setdefault(tuple(np.round(quad / 4).astype(int).ravel()), quad)
        return list(unique.values())

    def aday_siralama(self, candidates: list, ctx: dict) -> list[tuple[float, np.ndarray]]:
        """Adayları puanlar; en iyilerin kenarlarını oturtup sınıra uzatılmış türevlerini ekler.

        Önce seyrek örneklemeyle eleme yapılır, tam puan en iyi 30 adaya hesaplanır.
        """
        coarse = sorted(candidates, key=lambda qd: -self.aday_puanlama(qd, ctx, coarse=True))
        scored = [(self.aday_puanlama(qd, ctx), qd) for qd in coarse[:30]]
        scored = [(s, qd) for s, qd in scored if s > 0]
        scored += [self.aday_iyilestirme(qd, s, ctx) for s, qd in scored]
        for _, quad in sorted(scored, key=lambda x: -x[0])[:3]:
            for moved in self._extended_to_border(quad, ctx["lab"].shape):
                score = self.aday_puanlama(moved, ctx)
                if score > 0:
                    scored.append(self.aday_iyilestirme(moved, score, ctx))
        return self._without_small_objects(scored, ctx["lab"].shape)

    @staticmethod
    def _without_small_objects(scored: list, shape: tuple) -> list:
        """Görüntünün %8'inden küçük adayları, yakın puanlı daha büyük bir aday varsa eler.

        Uzaktan çekilmiş fiş küçük olabilir; ancak masadaki renkli bir kart veya kalem
        kutusu da küçük ve çok net bir dörtgendir. Fotoğrafı çekilen nesne büyük olandır.
        """
        large = [(s, qd) for s, qd in scored
                 if cv2.contourArea(qd.reshape(-1, 1, 2)) >= 0.08 * shape[0] * shape[1]]
        if large and max(s for s, _ in large) >= max(s for s, _ in scored) - 0.3:
            return large
        return scored

    @staticmethod
    def _frame_corners(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        return np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])

    def dort_kose_bulma(self, image: np.ndarray) -> dict:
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
        small, scale = goruntu_kucultme(image, self.max_dim)
        closed = self.morfolojik_kapama(small)
        ctx = self._prepare_scoring(small, closed)
        scored = self.aday_siralama(self.aday_uretme(small, closed), ctx)

        score = max((s for s, _ in scored), default=-1.0)
        full_frame = score < self.full_frame_score
        if full_frame:
            # Köşeler küçük kopyadan büyütülmez; yuvarlama sağdan ve alttan birkaç piksel keserdi.
            corners, corners_small = (self._frame_corners(im) for im in (image, small))
        else:
            quad_score, quad = self.dis_sinir_secme(scored, ctx)
            if quad_score >= score:  # Dış sınır kuralı başka dörtgene geçmediyse
                quad = self._slide_sides(quad, quad_score, ctx)
            corners_small = self.son_duzeltme(quad, ctx)
            score = self.aday_puanlama(corners_small, ctx)
            corners = corners_small / scale

        return {
            "corners": corners,
            "corners_small": corners_small,
            "closed_gray": cv2.cvtColor(closed, cv2.COLOR_BGR2GRAY),
            "small_image": small,
            "scale": scale,
            "fallback_used": full_frame,
            "score": score,
        }
