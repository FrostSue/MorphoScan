"""Gözle doğrulanmış test sonuçlarından README doğruluk grafiğini üretir.

Kullanım:  python scripts/sonuc_grafigi.py
Kaynak:    tests/unseen_photos.json (geliştirmede hiç kullanılmayan fotoğraflar)
           tests/expected_corners.json (geliştirmede kullanılan fotoğraflar)
Çıktı:     docs/sonuc_grafigi.png

Ana oran yalnızca hiç görülmemiş fotoğraflardan hesaplanır; geliştirmede kullanılanlar
ayrı bir çubuktur. Sentetik örnekler kolay olduğundan hiçbir orana katılmaz.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
UNSEEN = ROOT / "tests" / "unseen_photos.json"
SEEN = ROOT / "tests" / "expected_corners.json"
TARGET = ROOT / "docs" / "sonuc_grafigi.png"

# Sonuçlar iyiden kötüye sıralıdır; renkler renk körlüğü için doğrulanmış palettir.
OUTCOMES = [
    ("sinir", "Belge sınırı doğru bulundu", "#1b64be", "#ffffff"),
    ("tam_dogru", "Tam kare, doğru (düz tarama)", "#84b9f3", "#0b0b0b"),
    ("tam_eksik", "Tam kare, sınır bulunamadı", "#f2a600", "#0b0b0b"),
    ("hatali", "Yanlış kırpıldı", "#dc3c3d", "#ffffff"),
]
# Dosya adı önekleri -> kategori; "yeni_" ile başlayanlar hiç görülmemiş fotoğraflardır.
CATEGORIES = [
    (("gercek",), "Belge fotoğrafı"),
    (("fatura",), "Fatura"),
    (("makbuz", "yeni_fis"), "Makbuz / fiş"),
    (("bilet", "yeni_bilet"), "Bilet"),
    (("belge", "yeni_form"), "Form / dilekçe"),
    (("ornek",), "Sentetik"),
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


def is_correct(counts) -> int:
    return counts["sinir"] + counts["tam_dogru"]


def main() -> None:
    unseen, seen = ({stem: outcome(info) for stem, info in json.loads(p.read_text(encoding="utf-8")).items()}
                    for p in (UNSEEN, SEEN))
    results = {**seen, **unseen}
    groups = [("Hiç görülmemiş fotoğraflar", Counter(unseen.values())),
              ("Geliştirmede kullanılan fotoğraflar",
               Counter(res for stem, res in seen.items() if not stem.startswith(SYNTHETIC)))]
    main_counts = groups[0][1]
    total, correct = sum(main_counts.values()), is_correct(main_counts)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(9, 7.4), dpi=170, facecolor=SURFACE)
    fig.text(0.04, 0.965, f"%{100 * correct / total:.0f} doğru sonuç", fontsize=24,
             fontweight="bold", color=INK, va="top")
    fig.text(0.04, 0.905,
             f"Geliştirmede hiç kullanılmayan {total} gerçek fotoğraf:  {correct} doğru  ·  "
             f"{main_counts['tam_eksik']} kırpılmadan bırakıldı  ·  {main_counts['hatali']} yanlış kırpıldı",
             fontsize=10.5, color=INK_2, va="top")

    # Genel dağılım: her fotoğraf grubu için bir %100 yığılmış çubuk.
    for (label, counts), bottom in zip(groups, (0.775, 0.665)):
        n = sum(counts.values())
        fig.text(0.04, bottom + 0.067, label, fontsize=9.5, color=INK)
        fig.text(0.96, bottom + 0.067, f"{is_correct(counts)}/{n} doğru  (%{100 * is_correct(counts) / n:.0f})",
                 fontsize=9.5, color=INK, ha="right")
        ax = fig.add_axes([0.04, bottom, 0.92, 0.06])
        stacked_bar(ax, 0, counts, n, 0.9, lambda k, t: f"{k}")
        ax.set_xlim(0, n)
        ax.axis("off")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in OUTCOMES]
    fig.legend(handles, [label for _, label, _, _ in OUTCOMES], loc="upper left",
               bbox_to_anchor=(0.03, 0.655), ncol=4, frameon=False, fontsize=8.5,
               handlelength=1.1, handleheight=1.1, columnspacing=1.4, labelcolor=INK)

    # Kategori bazında dağılım: iki grup birlikte.
    fig.text(0.04, 0.555, "Kategoriye göre, iki grup birlikte (görüntü sayısı)", fontsize=10, color=INK_2)
    ax2 = fig.add_axes([0.20, 0.03, 0.58, 0.51])
    rows = [Counter(res for stem, res in results.items() if stem.startswith(keys)) for keys, _ in CATEGORIES]
    widest, real_rows = max(sum(c.values()) for c in rows), len(CATEGORIES) - 1
    for i, ((keys, label), counts) in enumerate(zip(CATEGORIES, rows)):
        synthetic = SYNTHETIC in keys
        # Sentetik satır, ayırıcı çizginin altında ve oranlardan ayrı durur.
        y, n = (-0.2 if synthetic else real_rows - i), sum(counts.values())
        color = INK_2 if synthetic else INK
        stacked_bar(ax2, y, counts, n, 0.62, lambda k, t: str(k))
        ax2.text(widest * 1.03, y, f"{is_correct(counts)}/{n} doğru  (%{100 * is_correct(counts) / n:.0f})",
                 va="center", fontsize=9, color=color)
        ax2.text(-widest * 0.02, y, f"{label}\n(orana dahil değil)" if synthetic else label, va="center",
                 ha="right", fontsize=9.5, color=color, linespacing=1.3)
    ax2.plot([-widest * 0.27, widest * 1.33], [0.4, 0.4], color=RULE, linewidth=0.8, clip_on=False)
    ax2.set_xlim(0, widest)
    ax2.set_ylim(-0.7, real_rows + 0.5)
    ax2.axis("off")

    TARGET.parent.mkdir(exist_ok=True)
    fig.savefig(TARGET, facecolor=SURFACE)
    print(TARGET.relative_to(ROOT), *(f"{label}: {is_correct(c)}/{sum(c.values())} doğru" for label, c in groups), sep="  ·  ")


if __name__ == "__main__":
    main()
