import argparse
import sys
from pathlib import Path

import cv2

from src.gallery import galeri_olusturma
from src.pdf import pdf_olusturma
from src.visualizer import PipelineVisualizer
from src.utils import generate_sample_document, goruntu_okuma

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
IPHONE_EXTENSIONS = {".heic", ".heif"}
# Tek bir fotoğraf yüzünden çıkabilecek hatalar; toplu işlem bunlarda durmaz.
IMAGE_ERRORS = (OSError, ValueError, MemoryError, cv2.error)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MorphoScan — Morfolojik Belge Tarama Sistemi",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Kullanım Örnekleri:
  python main.py --image belge.jpg
  python main.py --batch data/samples/
  python main.py --batch data/samples/ --panel
  python main.py --batch data/samples/ --pdf
  python main.py --generate-samples

Çıktılar:
  outputs/taramalar/   tarama sonuçları
  outputs/paneller/    6 panelli işlem görselleri (yalnızca --panel ile)
  outputs/gallery.html toplu işlem galerisi
  outputs/taramalar.pdf bütün taramalar tek dosyada (yalnızca --pdf ile)

Desteklenen biçimler: JPG, PNG, WebP, BMP, TIFF (iPhone'un HEIC biçimi desteklenmez)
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
        "--panel",
        action="store_true",
        help="Her görüntü için ara adımları gösteren 6 panelli işlem görselini de üret",
    )
    p.add_argument(
        "--pdf",
        action="store_true",
        help="Taramaları tek PDF dosyasında topla (her sayfada bir tarama)",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Çıktı dizini. Varsayılan: outputs",
    )
    return p


def heic_hint(files: list[Path]) -> str:
    if not any(f.suffix.lower() in IPHONE_EXTENSIONS for f in files):
        return ""
    return ("\n    HEIC dosyalarını JPG'ye çevirin ya da iPhone'da Ayarlar > Kamera > Biçimler"
            "\n    bölümünden \"En Uyumlu\" seçeneğini açın; yeni fotoğraflar JPG kaydedilir.")


def make_visualizer(output_dir: str, panel: bool) -> PipelineVisualizer:
    try:
        return PipelineVisualizer(output_dir=output_dir, panel=panel)
    except OSError as exc:
        reason = "bu adda bir dosya var" if isinstance(exc, FileExistsError) else exc.strerror
        print(f"[HATA] Çıktı dizini oluşturulamadı: {output_dir} ({reason})")
        sys.exit(1)


def pdf_kaydetme(scan_paths: list[str], path: Path) -> bool:
    """PDF'i yazar; yazılamazsa (örneğin eski kopya açıksa) nedenini söyler."""
    try:
        print(f"    PDF            : {pdf_olusturma(scan_paths, str(path))} ({len(scan_paths)} sayfa)")
        return True
    except OSError as exc:
        print(f"[HATA] PDF yazılamadı: {path} ({exc.strerror}). "
              "Dosya başka bir programda açıksa kapatıp yeniden deneyin.")
        return False


def tek_goruntu_isleme(image_path: str, output_dir: str, panel: bool, pdf: bool = False) -> None:
    print(f"\n[→] Görüntü işleniyor: {image_path}")
    path = Path(image_path)
    try:
        image = goruntu_okuma(image_path)
        viz = make_visualizer(output_dir, panel)
        result = viz.belge_tarama(image, stem=path.stem, source=image_path)
    except IMAGE_ERRORS as exc:
        print(f"[HATA] {exc}{heic_hint([path])}")
        sys.exit(1)
    print(f"\n[✓] Tamamlandı — {result['total_ms']:.1f} ms")
    if pdf and not pdf_kaydetme([result["scan_path"]], Path(result["scan_path"]).with_suffix(".pdf")):
        sys.exit(1)


def toplu_isleme(directory: str, output_dir: str, panel: bool, pdf: bool = False) -> None:
    folder = Path(directory)
    if not folder.is_dir():
        print(f"[HATA] Klasör bulunamadı: {directory}")
        sys.exit(1)

    entries = [f for f in sorted(folder.iterdir()) if f.is_file()]
    files = [f for f in entries if f.suffix.lower() in EXTENSIONS]
    unsupported = [f for f in entries if f.suffix.lower() not in EXTENSIONS
                   and not f.name.startswith(".")
                   and f.name.lower() not in ("thumbs.db", "desktop.ini")]
    unsupported_note = ""
    if unsupported:
        unsupported_note = (f"Desteklenmeyen dosyalar ({len(unsupported)}): "
                            f"{', '.join(f.name for f in unsupported)}{heic_hint(unsupported)}")
    if not files:
        print(f"[HATA] Desteklenen görüntü dosyası bulunamadı: {directory}")
        if unsupported_note:
            print(f"    {unsupported_note}")
        sys.exit(1)

    print(f"\n[→] Toplu işlem: {len(files)} görüntü bulundu")
    viz = make_visualizer(output_dir, panel)
    results, skipped, stopped = [], [], False
    for idx, fpath in enumerate(files, 1):
        print(f"\n[{idx}/{len(files)}] {fpath.name}")
        # Tek bir bozuk dosya diğer görüntülerin işlenmesini engellememeli.
        try:
            result = viz.belge_tarama(
                goruntu_okuma(str(fpath)), stem=fpath.stem, source=str(fpath))
        except IMAGE_ERRORS as exc:
            print(f"  [!] Atlandı: {exc}")
            skipped.append(fpath.name)
            continue
        except KeyboardInterrupt:  # Ctrl+C: o ana kadar taranan fotoğrafların galerisi yine çıkar
            stopped = True
            break
        result["source_path"] = str(fpath)
        results.append(result)

    if not results:
        print("\n[HATA] Hiçbir görüntü işlenemedi.")
        if unsupported_note:
            print(f"    {unsupported_note}")
        sys.exit(1)

    avg_ms = sum(r["total_ms"] for r in results) / len(results)
    gallery_path = galeri_olusturma(output_dir, results)
    print("\n[!] Toplu işlem durduruldu." if stopped else "\n[✓] Toplu işlem tamamlandı.")
    print(f"    İşlenen        : {len(results)}/{len(files)} görüntü")
    print(f"    Ortalama süre  : {avg_ms:.1f} ms/görüntü")
    print(f"    Galeri         : {gallery_path}")
    pdf_ok = not pdf or pdf_kaydetme([r["scan_path"] for r in results], Path(output_dir) / "taramalar.pdf")
    review = [r["stem"] for r in results if r["needs_review"]]
    if review:
        print(f"    Kontrol edilmeli ({len(review)}): {', '.join(review)}")
    if skipped:
        print(f"    Atlanan dosyalar ({len(skipped)}): {', '.join(skipped)}")
    if unsupported_note:
        print(f"    {unsupported_note}")
    if stopped:
        sys.exit(130)
    if not pdf_ok:
        sys.exit(1)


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
        tek_goruntu_isleme(args.image, output_dir=args.output_dir, panel=args.panel, pdf=args.pdf)
        return

    if args.batch:
        toplu_isleme(args.batch, output_dir=args.output_dir, panel=args.panel, pdf=args.pdf)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
