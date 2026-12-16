import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from .detector import DocumentDetector
from .enhancer import DocumentEnhancer
from .utils import save_image


class PipelineVisualizer:
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.detector = DocumentDetector()
        self.enhancer = DocumentEnhancer()

    def _draw_contour_on_image(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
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

    def process_and_visualize(self, image: np.ndarray, stem: str, mode: str = "bw") -> dict:
        t0 = time.perf_counter()
        detection = self.detector.detect(image)
        t1 = time.perf_counter()
        enhancement = self.enhancer.process(image, detection["corners"], mode=mode)
        t2 = time.perf_counter()

        detection_ms = (t1 - t0) * 1000
        enhancement_ms = (t2 - t1) * 1000
        total_ms = (t2 - t0) * 1000

        contour_vis = self._draw_contour_on_image(
            detection["small_image"], detection["corners_small"]
        )

        final_output = enhancement["result_color"] if mode == "color" else enhancement["result_bw"]

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.patch.set_facecolor("#1a1a2e")
        plt.rcParams["font.family"] = "DejaVu Sans"

        panels = [
            (self._bgr_to_rgb(detection["small_image"]), "1. Orijinal Giriş Görüntüsü", "gray"),
            (detection["closed_gray"], "2. Morfolojik Kapama\n(Yazıların Silinmesi)", "gray"),
            (self._bgr_to_rgb(contour_vis), "3. Aday Dörtgen Puanlama\nve Seçilen 4 Köşe", None),
            (self._bgr_to_rgb(enhancement["warped"]), "4. Perspektif Düzeltme\n(Kuşbakışı Görünüm)", None),
            (self._bgr_to_rgb(final_output) if len(final_output.shape) == 3 else final_output,
             "5. Gölge Temizleme ve Adaptif Eşikleme\n(Tarayıcı Çıktısı)", "gray" if mode == "bw" else None),
            (None, "6. İşlem Süresi ve Köşe Koordinatları", None),
        ]

        for idx, (ax, (img, title, cmap)) in enumerate(zip(axes.flat, panels)):
            ax.set_facecolor("#16213e")
            ax.set_title(title, color="white", fontsize=9, pad=6, fontweight="bold")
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
                    f"Tam Kare  : {'Evet (belge kadrajı dolduruyor)' if detection['fallback_used'] else 'Hayır'}",
                    f"Çıktı Modu : {'Renkli' if mode == 'color' else 'Siyah-Beyaz'}",
                ]
                ax.text(
                    0.05, 0.95, "\n".join(info_lines),
                    transform=ax.transAxes,
                    fontsize=9, verticalalignment="top",
                    color="#e0e0e0", fontfamily="monospace",
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="#0f3460", alpha=0.8),
                )

        plt.suptitle(
            "MorphoScan — Morfolojik Belge Tarama Boru Hattı",
            color="white", fontsize=13, fontweight="bold", y=1.01,
        )
        plt.tight_layout()

        fig_path = str(self.output_dir / f"{stem}_pipeline.png")
        plt.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

        out_path = str(self.output_dir / f"{stem}_tarama.{'jpg' if mode == 'color' else 'png'}")
        save_image(final_output, out_path)

        print(f"  [✓] Görüntü      : {stem}")
        print(f"  [✓] Tespit       : {detection_ms:.1f} ms")
        print(f"  [✓] İyileştirme  : {enhancement_ms:.1f} ms")
        print(f"  [✓] Toplam       : {total_ms:.1f} ms")
        print(f"  [✓] Tarama Çıktı : {out_path}")
        print(f"  [✓] Görsel Panel : {fig_path}")

        return {
            "stem": stem,
            "scan_path": out_path,
            "dashboard_path": fig_path,
            "total_ms": total_ms,
            "corners": detection["corners"],
            "fallback_used": detection["fallback_used"],
            "score": detection["score"],
        }

    def run_webcam(self, mode: str = "bw") -> None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[HATA] Kamera açılamadı.")
            return

        print("\n[📷 CANLI KAMERA MODU]")
        print("  BOŞLUK  → Belgeyi tara ve kaydet")
        print("  Q / ESC → Çıkış\n")

        scan_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            preview = frame.copy()
            try:
                det = self.detector.detect(frame)
                pts = det["corners_small"] * (frame.shape[1] / det["small_image"].shape[1])
                pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(preview, [pts_int], True, (0, 255, 0), 2)
                for pt in pts:
                    cv2.circle(preview, tuple(pt.astype(int)), 6, (0, 0, 255), -1)
                status = "Tam Kare" if det["fallback_used"] else "Tespit Edildi"
                color = (0, 165, 255) if det["fallback_used"] else (0, 255, 0)
                cv2.putText(preview, f"Durum: {status}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            except Exception:
                cv2.putText(preview, "Tespit Hatasi", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.putText(preview, "BOSLUK: Tara | Q: Cikis", (10, preview.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("MorphoScan - Canli Onizleme", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key == ord(" "):
                scan_count += 1
                stem = f"webcam_{scan_count:03d}"
                print(f"\n[📸 Taranıyor: {stem}]")
                self.process_and_visualize(frame, stem, mode=mode)
                print(f"[✓] Kaydedildi: outputs/{stem}_tarama.*\n")

        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[✓] Kamera kapatıldı. Toplam tarama: {scan_count}")
