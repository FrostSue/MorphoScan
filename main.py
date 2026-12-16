import argparse
import sys
from pathlib import Path

import cv2

from src.gallery import build_gallery
from src.visualizer import PipelineVisualizer
from src.utils import load_image, generate_sample_document


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MorphoScan — Morfolojik Belge Tarama Sistemi",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Kullanım Örnekleri:
  python main.py --image belge.jpg
  python main.py --image belge.jpg --mode color
  python main.py --batch data/samples/
  python main.py --batch data/samples/ --mode color
  python main.py --webcam
  python main.py --webcam --mode color
  python main.py --generate-samples
        """,
    )
    p.add_argument("--image", type=str, help="Tek bir görüntü dosyasının yolu")
    p.add_argument("--batch", type=str, help="Toplu işlem için klasör yolu")
    p.add_argument("--webcam", action="store_true", help="Canlı kamera modunu başlat")
    p.add_argument(
        "--mode",
        choices=["bw", "color"],
        default="bw",
        help="Çıktı modu: 'bw' (siyah-beyaz) veya 'color' (renkli). Varsayılan: bw",
    )
    p.add_argument(
        "--generate-samples",
        action="store_true",
        help="data/samples/ dizinine sentetik örnek belgeler üret",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Çıktı dizini. Varsayılan: outputs",
    )
    return p


def run_single(image_path: str, mode: str, output_dir: str) -> None:
    print(f"\n[→] Görüntü işleniyor: {image_path}")
    image = load_image(image_path)
    stem = Path(image_path).stem
    viz = PipelineVisualizer(output_dir=output_dir)
    result = viz.process_and_visualize(image, stem=stem, mode=mode)
    print(f"\n[✓] Tamamlandı — {result['total_ms']:.1f} ms")


def run_batch(directory: str, mode: str, output_dir: str) -> None:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    folder = Path(directory)
    if not folder.is_dir():
        print(f"[HATA] Klasör bulunamadı: {directory}")
        sys.exit(1)

    files = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in extensions]
    if not files:
        print(f"[HATA] Desteklenen görüntü dosyası bulunamadı: {directory}")
        sys.exit(1)

    print(f"\n[→] Toplu işlem: {len(files)} görüntü bulundu")
    viz = PipelineVisualizer(output_dir=output_dir)
    results = []
    for idx, fpath in enumerate(files, 1):
        print(f"\n[{idx}/{len(files)}] {fpath.name}")
        image = load_image(str(fpath))
        results.append(viz.process_and_visualize(image, stem=fpath.stem, mode=mode))

    avg_ms = sum(r["total_ms"] for r in results) / len(results)
    gallery_path = build_gallery(output_dir, results)
    print(f"\n[✓] Toplu işlem tamamlandı.")
    print(f"    Toplam görüntü : {len(files)}")
    print(f"    Ortalama süre  : {avg_ms:.1f} ms/görüntü")
    print(f"    Galeri         : {gallery_path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.generate_samples:
        print("\n[→] Sentetik örnek belgeler üretiliyor...")
        paths = generate_sample_document(output_dir="data/samples", count=5)
        print(f"[✓] {len(paths)} örnek belge üretildi:")
        for p in paths:
            print(f"    {p}")
        return

    if args.webcam:
        viz = PipelineVisualizer(output_dir=args.output_dir)
        viz.run_webcam(mode=args.mode)
        return

    if args.image:
        run_single(args.image, mode=args.mode, output_dir=args.output_dir)
        return

    if args.batch:
        run_batch(args.batch, mode=args.mode, output_dir=args.output_dir)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
