import argparse
import sys
from collections import Counter
from pathlib import Path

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
  python main.py --batch data/samples/ --panel
  python main.py --generate-samples

Çıktılar:
  outputs/taramalar/   tarama sonuçları
  outputs/paneller/    6 panelli işlem görselleri (yalnızca --panel ile)
  outputs/gallery.html toplu işlem galerisi
        """,
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument("--image", type=str, help="Tek bir görüntü dosyasının yolu")
    source.add_argument("--batch", type=str, help="Toplu işlem için klasör yolu")
    source.add_argument(
        "--generate-samples",
        action="store_true",
        help="data/samples/ dizinine sentetik örnek belgeler üret",
    )
    p.add_argument(
        "--mode",
        choices=["bw", "color"],
        default="bw",
        help="Çıktı modu: 'bw' (siyah-beyaz) veya 'color' (renkli). Varsayılan: bw",
    )
    p.add_argument(
        "--panel",
        action="store_true",
        help="Her görüntü için ara adımları gösteren 6 panelli işlem görselini de üret",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Çıktı dizini. Varsayılan: outputs",
    )
    return p


def run_single(image_path: str, mode: str, output_dir: str, panel: bool) -> None:
    print(f"\n[→] Görüntü işleniyor: {image_path}")
    try:
        image = load_image(image_path)
        viz = PipelineVisualizer(output_dir=output_dir, panel=panel)
        result = viz.process_and_visualize(image, stem=Path(image_path).stem, mode=mode)
    except (OSError, ValueError) as exc:
        print(f"[HATA] {exc}")
        sys.exit(1)
    print(f"\n[✓] Tamamlandı — {result['total_ms']:.1f} ms")


def output_stems(files: list[Path]) -> list[str]:
    """Her dosya için benzersiz çıktı adı.

    ``fis.jpg`` ile ``fis.png`` aynı çıktının üzerine yazmasın diye adı çakışan
    dosyalara uzantı eklenir (``fis_jpg``, ``fis_png``). Windows dosya adlarında
    büyük/küçük harf ayrımı yapmadığından karşılaştırma da yapmaz.
    """
    counts = Counter(f.stem.lower() for f in files)
    used = {stem for stem, n in counts.items() if n == 1}
    stems = []
    for f in files:
        stem = f.stem
        if counts[stem.lower()] > 1:
            base = stem = f"{f.stem}_{f.suffix[1:].lower()}"
            n = 2
            while stem.lower() in used:
                stem, n = f"{base}_{n}", n + 1
            used.add(stem.lower())
        stems.append(stem)
    return stems


def run_batch(directory: str, mode: str, output_dir: str, panel: bool) -> None:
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
    viz = PipelineVisualizer(output_dir=output_dir, panel=panel)
    results, skipped = [], []
    for idx, (fpath, stem) in enumerate(zip(files, output_stems(files)), 1):
        print(f"\n[{idx}/{len(files)}] {fpath.name}")
        # Tek bir bozuk dosya diğer görüntülerin işlenmesini engellememeli.
        try:
            result = viz.process_and_visualize(load_image(str(fpath)), stem=stem, mode=mode)
        except (OSError, ValueError) as exc:
            print(f"  [!] Atlandı: {exc}")
            skipped.append(fpath.name)
            continue
        result["source_path"] = str(fpath)
        results.append(result)

    if not results:
        print("\n[HATA] Hiçbir görüntü işlenemedi.")
        sys.exit(1)

    avg_ms = sum(r["total_ms"] for r in results) / len(results)
    gallery_path = build_gallery(output_dir, results)
    print(f"\n[✓] Toplu işlem tamamlandı.")
    print(f"    İşlenen        : {len(results)}/{len(files)} görüntü")
    print(f"    Ortalama süre  : {avg_ms:.1f} ms/görüntü")
    print(f"    Galeri         : {gallery_path}")
    if skipped:
        print(f"    Atlanan dosyalar ({len(skipped)}): {', '.join(skipped)}")


def ensure_unicode_output() -> None:
    """Çıktı dosyaya yönlendirildiğinde Windows'un yerel kodlaması (cp1254) ``→`` ve
    ``✓`` karakterlerini yazamaz ve program çöker; bu durumda UTF-8'e geçilir."""
    try:
        "→✓".encode(sys.stdout.encoding or "ascii")
    except UnicodeEncodeError:
        sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ensure_unicode_output()
    parser = build_parser()
    args = parser.parse_args()

    if args.generate_samples:
        print("\n[→] Sentetik örnek belgeler üretiliyor...")
        paths = generate_sample_document(output_dir="data/samples", count=5)
        print(f"[✓] {len(paths)} örnek belge üretildi:")
        for p in paths:
            print(f"    {p}")
        return

    if args.image:
        run_single(args.image, mode=args.mode, output_dir=args.output_dir, panel=args.panel)
        return

    if args.batch:
        run_batch(args.batch, mode=args.mode, output_dir=args.output_dir, panel=args.panel)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
