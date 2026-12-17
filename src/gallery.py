import html
from pathlib import Path

CATEGORIES = [
    ("fatura", "Fatura"),
    ("makbuz", "Makbuz"),
    ("bilet", "Bilet"),
    ("belge", "Belge"),
    ("gercek", "Belge Fotoğrafı"),
    ("ornek", "Sentetik"),
]

_STYLE = """
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0d1117;color:#e6edf3;font-family:'Segoe UI',sans-serif;padding:20px}
h1{text-align:center;font-size:1.6rem;margin-bottom:6px;color:#58a6ff}
.subtitle{text-align:center;color:#8b949e;font-size:.9rem;margin-bottom:24px}
.stats{display:flex;justify-content:center;gap:24px;margin-bottom:28px;flex-wrap:wrap}
.stat{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 24px;text-align:center}
.stat span{display:block;font-size:1.8rem;font-weight:700;color:#58a6ff}
.stat small{color:#8b949e;font-size:.8rem}
.filters{display:flex;justify-content:center;gap:10px;margin-bottom:20px;flex-wrap:wrap}
.filters button{background:#21262d;border:1px solid #30363d;color:#c9d1d9;padding:6px 16px;border-radius:20px;cursor:pointer;font-size:.85rem}
.filters button.active,.filters button:hover{background:#1f6feb;border-color:#1f6feb;color:#fff}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:20px}
.card{background:#161b22;border:1px solid #30363d;border-radius:12px;overflow:hidden}
.card:hover{border-color:#58a6ff}
.head{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;background:#0d1117;font-size:.85rem}
.head b{color:#58a6ff}
.badge{font-size:.75rem;padding:2px 10px;border-radius:10px;background:#1f3d2b;color:#7ee2a8}
.badge.full{background:#3d2f1f;color:#f0b46b}
.card img{width:100%;display:block;cursor:zoom-in;background:#0d1117}
.modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);z-index:9;align-items:center;justify-content:center;flex-direction:column;gap:12px}
.modal.open{display:flex}
.modal img{max-width:95vw;max-height:88vh;border-radius:8px}
.modal p{color:#c9d1d9}
"""

_SCRIPT = """
const modal = document.getElementById('modal');
document.querySelectorAll('.card img').forEach(img => img.addEventListener('click', () => {
  modal.querySelector('img').src = img.src;
  modal.querySelector('p').textContent = img.alt;
  modal.classList.add('open');
}));
modal.addEventListener('click', () => modal.classList.remove('open'));
document.addEventListener('keydown', e => { if (e.key === 'Escape') modal.classList.remove('open'); });
document.querySelectorAll('.filters button').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('.filters button').forEach(b => b.classList.toggle('active', b === btn));
  document.querySelectorAll('.card').forEach(c => {
    c.style.display = (btn.dataset.cat === 'all' || c.dataset.cat === btn.dataset.cat) ? '' : 'none';
  });
}));
"""


def _category(stem: str) -> str:
    for key, _ in CATEGORIES:
        if stem.startswith(key):
            return key
    return "diger"


def build_gallery(output_dir: str, results: list[dict]) -> str:
    """Toplu işlem sonuçlarından, çıktı dizinine göreli yollarla HTML galeri üretir."""
    out = Path(output_dir)
    cards = []
    for r in results:
        stem = html.escape(r["stem"])
        dash = html.escape(Path(r["dashboard_path"]).name)
        scan = html.escape(Path(r["scan_path"]).name)
        badge = ('<span class="badge full">Tam kare</span>' if r["fallback_used"]
                 else f'<span class="badge">Güven {r["score"]:.2f}</span>')
        cards.append(
            f'<div class="card" data-cat="{_category(r["stem"])}">'
            f'<div class="head"><b>{stem}</b><span>{r["total_ms"]:.0f} ms {badge}</span></div>'
            f'<img src="{dash}" alt="{stem} — işlem paneli" loading="lazy">'
            f'<img src="{scan}" alt="{stem} — tarama çıktısı" loading="lazy">'
            "</div>"
        )

    n = len(results)
    avg = sum(r["total_ms"] for r in results) / n if n else 0.0
    full = sum(1 for r in results if r["fallback_used"])
    # Yalnızca sonuçlarda bulunan kategorilerin düğmesi gösterilir; kullanıcının
    # kendi adlandırdığı fotoğraflar "Diğer" altında toplanır.
    present = {_category(r["stem"]) for r in results}
    buttons = ['<button class="active" data-cat="all">Tümü</button>'] + [
        f'<button data-cat="{key}">{label}</button>'
        for key, label in CATEGORIES + [("diger", "Diğer")] if key in present
    ]
    page = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>MorphoScan — Sonuç Galerisi</title>
<style>{_STYLE}</style>
</head>
<body>
<h1>MorphoScan — Sonuç Galerisi</h1>
<p class="subtitle">Morfolojik Kapama + Aday Dörtgen Puanlama + 4-Nokta Perspektif Dönüşümü</p>
<div class="stats">
  <div class="stat"><span>{n}</span><small>İşlenen Görüntü</small></div>
  <div class="stat"><span>{avg:.0f} ms</span><small>Ortalama Süre</small></div>
  <div class="stat"><span>{n - full}</span><small>Belge Sınırı Bulundu</small></div>
  <div class="stat"><span>{full}</span><small>Tam Kare</small></div>
</div>
<div class="filters">{''.join(buttons)}</div>
<div class="grid">{''.join(cards)}</div>
<div class="modal" id="modal"><img alt=""><p></p></div>
<script>{_SCRIPT}</script>
</body>
</html>
"""
    path = out / "gallery.html"
    path.write_text(page, encoding="utf-8")
    return str(path)
