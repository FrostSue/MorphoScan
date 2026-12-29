import json
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import DocumentDetector
from .enhancer import DocumentEnhancer
from .utils import goruntu_kaydetme

SCANS_DIR = "taramalar"
PANELS_DIR = "paneller"
SOURCES_FILE = "kaynaklar.json"
REVIEW_SCORE = 0.80  # Güven skoru bunun altındaki taramalar "kontrol et" diye işaretlenir


class PipelineVisualizer:
    """Belgeyi tarar ve çıktıyı kaydeder; istenirse 6 panelli işlem görselini de üretir.

    Taramalar ``<çıktı>/taramalar``, işlem panelleri ``<çıktı>/paneller`` altına yazılır.
    Panel üretimi taramadan yaklaşık iki kat uzun sürdüğü ve görüntü başına
    ortalama 1,5 MB yer kapladığı için varsayılan olarak kapalıdır.
    """

    def __init__(self, output_dir: str = "outputs", panel: bool = False):
        self.output_dir = Path(output_dir)
        self.scan_dir = self.output_dir / SCANS_DIR
        self.panel_dir = self.output_dir / PANELS_DIR
        self.scan_dir.mkdir(parents=True, exist_ok=True)
        self.panel = panel
        if panel:
            self.panel_dir.mkdir(parents=True, exist_ok=True)
        self.detector = DocumentDetector()
        self.enhancer = DocumentEnhancer()

    def sinir_cizme(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        vis = image.copy()
        pts = corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
        for pt in corners:
            cv2.circle(vis, tuple(pt.astype(int)), 8, (0, 0, 255), -1)
        return vis

    def _bgr_to_rgb(self, img: np.ndarray) -> np.ndarray:
        if len(img.shape) == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def panel_cizme(
        self, stem: str, detection: dict, enhancement: dict,
        timings: tuple[float, float, float],
    ) -> str:
        # Matplotlib yalnızca panel istendiğinde yüklenir; yalın taramada açılış süresi kısalır.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        detection_ms, enhancement_ms, total_ms = timings
        contour_vis = self.sinir_cizme(
            detection["small_image"], detection["corners_small"]
        )

        # Sütun ve satırlar (inç) görüntülerin en/boy oranına uyar; sabit boyutta
        # dikey veya çok yatay fotoğrafların çevresinde büyük boşluklar kalır.
        h, w = detection["small_image"].shape[:2]
        warped_h, warped_w = enhancement["warped"].shape[:2]
        column = min(max(4.6 * w / h, 3.9), 6.4)
        rows = [min(column * h / w, 4.6), min(max(column * warped_h / warped_w, 2.6), 4.6)]
        plt.rcParams["font.family"] = "DejaVu Sans"
        fig, axes = plt.subplots(
            2, 3, figsize=(3 * column + 0.6, sum(rows) + 2.2), layout="constrained",
            gridspec_kw={"height_ratios": rows},
        )
        fig.patch.set_facecolor("#1a1a2e")
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12)

        # Görüntü, başlık, o adımı yapan fonksiyonlar ve renk haritası.
        panels = [
            (self._bgr_to_rgb(detection["small_image"]), "1. Orijinal Giriş Görüntüsü",
             "goruntu_okuma()", "gray"),
            (detection["closed_gray"], "2. Morfolojik Kapama\n(Yazıların Silinmesi)",
             "morfolojik_kapama()", "gray"),
            (self._bgr_to_rgb(contour_vis), "3. Aday Dörtgen Puanlama\nve Seçilen 4 Köşe",
             "aday_puanlama() → dort_kose_bulma()", None),
            (self._bgr_to_rgb(enhancement["warped"]), "4. Perspektif Düzeltme\n(Kuşbakışı Görünüm)",
             "perspektif_duzeltme()", None),
            (enhancement["result_bw"], "5. Gölge Temizleme ve Adaptif Eşikleme\n(Tarayıcı Çıktısı)",
             "golge_temizleme() → adaptif_esikleme()", "gray"),
            (None, "6. İşlem Süresi ve Köşe Koordinatları", "belge_tarama()", None),
        ]

        for ax, (img, title, functions, cmap) in zip(axes.flat, panels):
            ax.set_facecolor("#16213e")
            # Başlığın sonundaki boş satıra fonksiyon adı yazılır.
            ax.set_title(title + "\n", color="white", fontsize=9, pad=6, fontweight="bold")
            ax.annotate(
                functions, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 4),
                textcoords="offset points", ha="center", va="bottom",
                color="#7ee0b5", fontsize=9, fontfamily="monospace",
            )
            ax.tick_params(colors="white", labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor("#0f3460")

            if img is not None:
                if cmap:
                    ax.imshow(img, cmap=cmap)
                else:
                    ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.axis("off")
                tl, tr, br, bl = detection["corners"]
                info_lines = [
                    f"Tespit Süresi : {detection_ms:.1f} ms",
                    f"İyileştirme Süresi : {enhancement_ms:.1f} ms",
                    f"Toplam İşlem : {total_ms:.1f} ms",
                    "",
                    f"Üst-Sol  : ({tl[0]:.0f}, {tl[1]:.0f})",
                    f"Üst-Sağ  : ({tr[0]:.0f}, {tr[1]:.0f})",
                    f"Alt-Sağ  : ({br[0]:.0f}, {br[1]:.0f})",
                    f"Alt-Sol  : ({bl[0]:.0f}, {bl[1]:.0f})",
                    "",
                    f"Güven Skoru : {max(detection['score'], 0.0):.2f}",
                    f"Tam Kare  : {'Evet (güvenilir sınır yok)' if detection['fallback_used'] else 'Hayır'}",
                ]
                ax.text(
                    0.5, 0.95, "\n".join(info_lines),
                    transform=ax.transAxes,
                    fontsize=9, verticalalignment="top", horizontalalignment="center",
                    multialignment="left",
                    color="#e0e0e0", fontfamily="monospace",
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="#0f3460", alpha=0.8),
                )

        fig.suptitle(
            "MorphoScan — Morfolojik Belge Tarama Boru Hattı",
            color="white", fontsize=13, fontweight="bold",
        )

        fig_path = str(self.panel_dir / f"{stem}_panel.png")
        fig.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        return fig_path

    def _output_stem(self, stem: str, source: str) -> str:
        """Çıktı adı: aynı fotoğraf yeniden taranırsa aynı ad, başka fotoğrafsa boş bir ad.

        Hangi taramanın hangi fotoğraftan geldiği ``kaynaklar.json`` dosyasında
        tutulur. Böylece ``ocak/fis.jpg`` ile ``subat/fis.jpg`` birbirinin
        taramasını silmez. Windows dosya adlarında büyük/küçük harf ayrımı
        yapmadığından karşılaştırma da yapmaz.
        """
        record = self.output_dir / SOURCES_FILE
        try:
            sources = dict(json.loads(record.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):  # Dosya yok veya elle bozulmuş
            sources = {}
        source = str(Path(source).resolve())
        name, n = stem, 1
        while ((self.scan_dir / f"{name}_tarama.png").exists()
               and sources.get(name.lower(), source) != source):
            n += 1
            name = f"{stem}_{n}"
        sources[name.lower()] = source
        record.write_text(json.dumps(sources, ensure_ascii=False, indent=1), encoding="utf-8")
        return name

    def belge_tarama(self, image: np.ndarray, stem: str, source: str | None = None) -> dict:
        """Görüntüyü tarayıp kaydeder. ``source`` verilirse başka fotoğrafın taraması ezilmez."""
        t0 = time.perf_counter()
        detection = self.detector.dort_kose_bulma(image)
        t1 = time.perf_counter()
        enhancement = self.enhancer.goruntu_iyilestirme(image, detection["corners"])
        t2 = time.perf_counter()

        detection_ms = (t1 - t0) * 1000
        enhancement_ms = (t2 - t1) * 1000
        total_ms = (t2 - t0) * 1000

        if source is not None:
            stem = self._output_stem(stem, source)
        out_path = str(self.scan_dir / f"{stem}_tarama.png")
        goruntu_kaydetme(enhancement["result_bw"], out_path)

        panel_path = None
        if self.panel:
            panel_path = self.panel_cizme(stem, detection, enhancement,
                                          (detection_ms, enhancement_ms, total_ms))

        print(f"  [✓] Görüntü      : {stem}")
        print(f"  [✓] Tespit       : {detection_ms:.1f} ms")
        print(f"  [✓] İyileştirme  : {enhancement_ms:.1f} ms")
        print(f"  [✓] Toplam       : {total_ms:.1f} ms")
        print(f"  [✓] Güven Skoru  : {max(detection['score'], 0.0):.2f}")
        if detection["fallback_used"]:
            print("  [!] Güvenilir belge sınırı bulunamadı, fotoğraf kırpılmadı (tam kare)")
        elif detection["score"] < REVIEW_SCORE:
            print("  [!] Güven skoru düşük, belge yanlış kırpılmış olabilir; taramayı kontrol edin")
        print(f"  [✓] Tarama Çıktı : {out_path}")
        if panel_path:
            print(f"  [✓] İşlem Paneli : {panel_path}")

        return {
            "stem": stem,
            "scan_path": out_path,
            "panel_path": panel_path,
            "total_ms": total_ms,
            "corners": detection["corners"],
            "fallback_used": detection["fallback_used"],
            "score": detection["score"],
            "needs_review": detection["fallback_used"] or detection["score"] < REVIEW_SCORE,
        }
