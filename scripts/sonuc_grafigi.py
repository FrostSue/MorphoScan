"""Gözle doğrulanmış test sonuçlarından README doğruluk grafiğini üretir.

Kullanım:  python scripts/sonuc_grafigi.py
Kaynak:    tests/expected_corners.json
Çıktı:     docs/sonuc_grafigi.png

Ana oran yalnızca gerçek fotoğraflardan hesaplanır. Sentetik örnekler kolay
olduğundan orana katılmaz; kategori bölümünde ayrı bir satırda gösterilir.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "expected_corners.json"
TARGET = ROOT / "docs" / "sonuc_grafigi.png"

# Sonuçlar iyiden kötüye sıralıdır; renkler renk körlüğü için doğrulanmış palettir.
OUTCOMES = [
    ("sinir", "Belge sınırı doğru bulundu", "#1b64be", "#ffffff"),
    ("tam_dogru", "Tam kare, doğru (düz tarama)", "#84b9f3", "#0b0b0b"),
    ("tam_eksik", "Tam kare, sınır bulunamadı", "#f2a600", "#0b0b0b"),
    ("hatali", "Yanlış bölge", "#dc3c3d", "#ffffff"),
]
CATEGORIES = [
    ("fatura", "Fatura"),
    ("makbuz", "Makbuz"),
    ("bilet", "Bilet"),
    ("belge", "Form / dilekçe"),
    ("gercek", "Belge fotoğrafı"),
    ("ornek", "Sentetik"),
]
SYNTHETIC = "ornek"
INK, INK_2, SURFACE, RULE = "#191919", "#666666", "#ffffff", "#d0d0d0"


def outcome(info: dict) -> str:
    if info["durum"] == "dogru":
        return "sinir"
    if info["durum"] == "tam_kare":
        return "tam_dogru" if info.get("dogru_sonuc") else "tam_eksik"
    return "hatali"


def stacked_bar(ax, y, counts, total, height, label_fmt):
    left = 0
    for key, _, color, text_color in OUTCOMES:
        n = counts.get(key, 0)
        if not n:
            continue
        ax.barh(y, n, left=left, height=height, color=color, edgecolor=SURFACE, linewidth=2)
        ax.text(left + n / 2, y, label_fmt(n, total), ha="center", va="center",
                color=text_color, fontsize=9, fontweight="bold")
        left += n


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    results = {stem: outcome(info) for stem, info in data.items()}
    real = {stem: res for stem, res in results.items() if not stem.startswith(SYNTHETIC)}
    total = len(real)
    overall = Counter(real.values())
    correct = overall["sinir"] + overall["tam_dogru"]
    no_bad_crop = total - overall["hatali"]

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(9, 6.4), dpi=170, facecolor=SURFACE)
    fig.text(0.04, 0.955, f"%{100 * correct / total:.0f} doğru sonuç", fontsize=24,
             fontweight="bold", color=INK, va="top")
    fig.text(0.04, 0.885,
             f"{total} gerçek fotoğraf:  {correct} doğru  ·  {overall['tam_eksik']} kırpılmadan "
             f"bırakıldı, belge kaybı yok  ·  {overall['hatali']} yanlış kırpıldı",
             fontsize=10.5, color=INK_2, va="top")

    # Genel dağılım: tek %100 yığılmış çubuk.
    ax1 = fig.add_axes([0.04, 0.70, 0.92, 0.09])
    stacked_bar(ax1, 0, overall, total, 0.8,
                lambda n, t: f"{n}  (%{100 * n / t:.0f})" if n / t > 0.09 else f"{n}")
    ax1.set_xlim(0, total)
    ax1.axis("off")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in OUTCOMES]
    fig.legend(handles, [label for _, label, _, _ in OUTCOMES], loc="upper left",
               bbox_to_anchor=(0.04, 0.685), ncol=4, frameon=False, fontsize=8.5,
               handlelength=1.1, handleheight=1.1, columnspacing=1.4, labelcolor=INK)

    # Kategori bazında dağılım.
    ax2 = fig.add_axes([0.20, 0.05, 0.58, 0.48])
    by_cat = {key: Counter() for key, _ in CATEGORIES}
    for stem, res in results.items():
        for key, _ in CATEGORIES:
            if stem.startswith(key):
                by_cat[key][res] += 1
                break
    widest = max(sum(c.values()) for c in by_cat.values())
    real_rows = len(CATEGORIES) - 1
    for i, (key, label) in enumerate(CATEGORIES):
        synthetic = key == SYNTHETIC
        # Sentetik satır, ayırıcı çizginin altında ve orandan ayrı durur.
        counts, y = by_cat[key], (-0.2 if synthetic else real_rows - i)
        n = sum(counts.values())
        if not n:
            continue
        stacked_bar(ax2, y, counts, n, 0.62, lambda k, t: str(k))
        ok = counts["sinir"] + counts["tam_dogru"]
        ax2.text(widest + 0.3, y, f"{ok}/{n} doğru  (%{100 * ok / n:.0f})", va="center",
                 fontsize=9, color=INK_2 if synthetic else INK)
        if synthetic:
            label = f"{label}\n(orana dahil değil)"
        ax2.text(-0.3, y, label, va="center", ha="right", fontsize=9.5,
                 color=INK_2 if synthetic else INK, linespacing=1.3)
    ax2.plot([-3.0, widest + 3.6], [0.4, 0.4], color=RULE, linewidth=0.8, clip_on=False)
    ax2.set_xlim(0, widest)
    ax2.set_ylim(-0.7, real_rows + 0.5)
    ax2.axis("off")
    fig.text(0.04, 0.56, "Kategoriye göre (görüntü sayısı)", fontsize=10, color=INK_2)

    TARGET.parent.mkdir(exist_ok=True)
    fig.savefig(TARGET, facecolor=SURFACE)
    print(f"{TARGET.relative_to(ROOT)}  —  gerçek fotoğraflar: {correct}/{total} doğru, "
          f"{no_bad_crop}/{total} yanlış kırpma yok")


if __name__ == "__main__":
    main()
