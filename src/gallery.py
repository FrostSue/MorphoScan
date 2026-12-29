import base64
import html
import os
from pathlib import Path
from urllib.parse import quote

import cv2

from .utils import goruntu_kucultme, goruntu_okuma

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
.search{display:block;width:min(420px,100%);margin:0 auto 16px;padding:10px 16px;border-radius:20px;border:1px solid #30363d;background:#161b22;color:#e6edf3;font:inherit}
.search:focus{outline:2px solid #1f6feb;border-color:#1f6feb}
.empty{text-align:center;color:#8b949e;padding:30px 0}
.filters{display:flex;justify-content:center;gap:10px;margin-bottom:20px;flex-wrap:wrap}
.filters button{background:#21262d;border:1px solid #30363d;color:#c9d1d9;padding:6px 16px;border-radius:20px;cursor:pointer;font-size:.85rem}
.filters button.active,.filters button:hover{background:#1f6feb;border-color:#1f6feb;color:#fff}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(480px,100%),1fr));gap:20px}
body.lock{overflow:hidden}
.card{background:#161b22;border:1px solid #30363d;border-radius:12px;overflow:hidden}
.card:hover{border-color:#58a6ff}
.head{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;background:#0d1117;font-size:.85rem}
.head b{color:#58a6ff}
.badge{font-size:.75rem;padding:2px 10px;border-radius:10px;background:#1f3d2b;color:#7ee2a8}
.badge.check{background:#3d2f1f;color:#f0b46b}
.card.check{border-color:#6b4f2a}
.card img{width:100%;display:block;cursor:zoom-in;background:#0d1117}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:2px;align-items:start;background:#0d1117}
.pair figure{margin:0}
.pair figcaption{font-size:.72rem;color:#8b949e;padding:4px 8px}
.modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.94);z-index:9;flex-direction:column}
.modal.open{display:flex}
.stage{flex:1;min-height:0;position:relative;overflow:hidden;display:flex;align-items:center;justify-content:center;cursor:zoom-in;touch-action:none}
.stage.zoomed{cursor:grab}
.stage.dragging{cursor:grabbing}
.stage img{max-width:95vw;max-height:100%;border-radius:6px;transform-origin:center center;user-select:none;-webkit-user-drag:none;will-change:transform}
.stage img.anim{transition:transform .15s ease-out}
.toolbar{display:flex;align-items:center;justify-content:center;gap:8px;padding:10px;background:#0d1117;border-top:1px solid #30363d;flex-wrap:wrap}
.toolbar button{background:#21262d;border:1px solid #30363d;color:#c9d1d9;min-width:36px;height:32px;padding:0 10px;border-radius:6px;cursor:pointer;font-size:.9rem}
.toolbar button:hover{background:#1f6feb;border-color:#1f6feb;color:#fff}
.toolbar .zoom{min-width:58px;text-align:center;color:#58a6ff;font-weight:600}
.toolbar .title{color:#c9d1d9;font-size:.85rem;margin:0 12px;max-width:40vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.toolbar .hint{color:#6e7681;font-size:.75rem}
@media (pointer:coarse){.toolbar .hint{display:none}}
"""

_SCRIPT = """
// ---- Yakınlaştırılabilir görüntüleyici ----
const modal = document.getElementById('modal');
const stage = modal.querySelector('.stage');
const view = stage.querySelector('img');
const zoomLabel = modal.querySelector('.zoom');
const title = modal.querySelector('.title');
const MIN = 1, MAX = 10;
let s = 1, tx = 0, ty = 0, list = [], idx = 0;

function apply(anim) {
  view.classList.toggle('anim', !!anim);
  view.style.transform = `translate(${tx}px, ${ty}px) scale(${s})`;
  zoomLabel.textContent = Math.round(s * 100) + '%';
  stage.classList.toggle('zoomed', s > 1);
}
function clampPan() {
  // Resim kenarı ekranın ortasını geçecek kadar uzaklaşmasın.
  const r = stage.getBoundingClientRect();
  const mx = Math.max(0, (view.offsetWidth * s - r.width) / 2 + r.width * 0.25);
  const my = Math.max(0, (view.offsetHeight * s - r.height) / 2 + r.height * 0.25);
  tx = Math.min(mx, Math.max(-mx, tx));
  ty = Math.min(my, Math.max(-my, ty));
}
// (cx, cy) ekran noktası sabit kalacak şekilde ölçeği değiştir.
function zoomAt(ns, cx, cy, anim) {
  ns = Math.min(MAX, Math.max(MIN, ns));
  const r = stage.getBoundingClientRect();
  const ox = r.left + r.width / 2, oy = r.top + r.height / 2;
  const px = (cx - ox - tx) / s, py = (cy - oy - ty) / s;
  s = ns;
  if (s === 1) { tx = 0; ty = 0; } else { tx = cx - ox - s * px; ty = cy - oy - s * py; clampPan(); }
  apply(anim);
}
function zoomCenter(f) {
  const r = stage.getBoundingClientRect();
  zoomAt(s * f, r.left + r.width / 2, r.top + r.height / 2, true);
}
function reset() { s = 1; tx = 0; ty = 0; apply(true); }
function show(i) {
  idx = (i + list.length) % list.length;
  view.src = list[idx].src;
  title.textContent = list[idx].alt + `  (${idx + 1}/${list.length})`;
  s = 1; tx = 0; ty = 0; apply(false);
}
function openAt(img) {
  list = [...document.querySelectorAll('.card')].filter(c => c.style.display !== 'none')
    .flatMap(c => [...c.querySelectorAll('img')]);
  modal.classList.add('open');
  document.body.classList.add('lock');
  show(list.indexOf(img));
}
function close() { modal.classList.remove('open'); document.body.classList.remove('lock'); }

document.querySelectorAll('.card img').forEach(img => img.addEventListener('click', () => openAt(img)));

stage.addEventListener('wheel', e => {
  e.preventDefault();
  zoomAt(s * Math.exp(-e.deltaY * 0.0015), e.clientX, e.clientY, false);
}, { passive: false });

// Sürükleyerek kaydırma (fare ve dokunmatik), iki parmakla yakınlaştırma.
const pts = new Map();
let moved = false, last = null, pinch = null, downOnBackdrop = false;
stage.addEventListener('pointerdown', e => {
  downOnBackdrop = e.target === stage;  // capture sonrası hedef hep stage olur
  stage.setPointerCapture(e.pointerId);
  pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  moved = false; last = { x: e.clientX, y: e.clientY };
  if (pts.size === 2) {
    const [a, b] = [...pts.values()];
    pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), s };
  }
});
stage.addEventListener('pointermove', e => {
  if (!pts.has(e.pointerId)) return;
  pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pts.size === 2 && pinch) {
    const [a, b] = [...pts.values()];
    zoomAt(pinch.s * Math.hypot(a.x - b.x, a.y - b.y) / pinch.d, (a.x + b.x) / 2, (a.y + b.y) / 2, false);
    moved = true; return;
  }
  const dx = e.clientX - last.x, dy = e.clientY - last.y;
  if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
  last = { x: e.clientX, y: e.clientY };
  if (s > 1) { stage.classList.add('dragging'); tx += dx; ty += dy; clampPan(); apply(false); }
});
function release(e) {
  pts.delete(e.pointerId);
  if (pts.size < 2) pinch = null;
  // Kıstırma bitince kalan parmağın eski konumu kullanılırsa resim sıçrar.
  if (pts.size === 1) last = { ...pts.values().next().value };
  stage.classList.remove('dragging');
}
stage.addEventListener('pointerup', e => {
  release(e);
  // Resmin dışına (boş alana) sürüklemeden tıklamak görüntüleyiciyi kapatır.
  if (!moved && downOnBackdrop && s === 1) close();
});
stage.addEventListener('pointercancel', release);
stage.addEventListener('dblclick', e => {
  if (s > 1) reset(); else zoomAt(3, e.clientX, e.clientY, true);
});

modal.querySelector('[data-act=in]').addEventListener('click', () => zoomCenter(1.5));
modal.querySelector('[data-act=out]').addEventListener('click', () => zoomCenter(1 / 1.5));
modal.querySelector('[data-act=reset]').addEventListener('click', reset);
modal.querySelector('[data-act=prev]').addEventListener('click', () => show(idx - 1));
modal.querySelector('[data-act=next]').addEventListener('click', () => show(idx + 1));
modal.querySelector('[data-act=close]').addEventListener('click', close);

document.addEventListener('keydown', e => {
  if (!modal.classList.contains('open')) return;
  if (e.key === 'Escape') close();
  else if (e.key === '+' || e.key === '=') zoomCenter(1.5);
  else if (e.key === '-' || e.key === '_') zoomCenter(1 / 1.5);
  else if (e.key === '0') reset();
  else if (e.key === 'ArrowRight') show(idx + 1);
  else if (e.key === 'ArrowLeft') show(idx - 1);
});

// ---- Ada göre arama, kategori ve "kontrol et" filtreleri ----
const search = document.querySelector('.search');
const empty = document.querySelector('.empty');
let category = 'all';

// Büyük/küçük harf, Türkçe karakter ve alt çizgi farkı aramayı etkilemez.
function plain(text) {
  return text.toLocaleLowerCase('tr').normalize('NFD').replace(/\\p{M}/gu, '')
    .replace(/ı/g, 'i').replace(/[^\\p{L}\\p{N}]+/gu, ' ').trim();
}
function filterCards() {
  const words = plain(search.value).split(' ');
  let count = 0;
  document.querySelectorAll('.card').forEach(c => {
    const name = plain(c.querySelector('b').textContent);
    const shown = (category === 'all' || c.dataset.cat === category
      || (category === 'check' && c.classList.contains('check'))) && words.every(w => name.includes(w));
    c.style.display = shown ? '' : 'none';
    count += shown;
  });
  empty.hidden = count > 0;
}
document.querySelectorAll('.filters button').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('.filters button').forEach(b => b.classList.toggle('active', b === btn));
  category = btn.dataset.cat;
  filterCards();
}));
search.addEventListener('input', filterCards);
filterCards();  // Sayfa yenilenince tarayıcı arama kutusundaki yazıyı koruyabilir.
"""


def _category(stem: str) -> str:
    for key, _ in CATEGORIES:
        if stem.startswith(key):
            return key
    return "diger"


def _link(path: str, base: Path) -> str:
    """Galeri dosyasına göre bağlantı; farklı sürücüdeki dosyalar için tam adres."""
    try:
        rel = os.path.relpath(path, base).replace(os.sep, "/")
    except ValueError:
        return html.escape(Path(path).resolve().as_uri())
    return html.escape(quote(rel))


def _photo(path: str, base: Path) -> str:
    """Orijinal fotoğrafın bağlantısı.

    Tarayıcılar TIFF gösteremediğinden bu dosyaların küçültülmüş bir JPEG kopyası
    sayfanın içine gömülür.
    """
    if Path(path).suffix.lower() not in (".tif", ".tiff"):
        return _link(path, base)
    small, _ = goruntu_kucultme(goruntu_okuma(path), 1600)
    data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def galeri_olusturma(output_dir: str, results: list[dict]) -> str:
    """Toplu işlem sonuçlarından, çıktı dizinine göreli yollarla HTML galeri üretir.

    İşlem paneli üretildiyse panel ile tarama alt alta, üretilmediyse orijinal
    fotoğraf ile tarama yan yana gösterilir. Programın emin olmadığı taramalar
    (``needs_review``) işaretlenir ve ayrı bir düğmeyle süzülebilir.
    """
    out = Path(output_dir)
    cards = []
    for r in results:
        stem = html.escape(r["stem"])
        scan = f'<img src="{_link(r["scan_path"], out)}" alt="{stem} — tarama çıktısı" loading="lazy">'
        if r.get("panel_path"):
            body = (f'<img src="{_link(r["panel_path"], out)}" alt="{stem} — işlem paneli" '
                    f'loading="lazy">{scan}')
        elif r.get("source_path"):
            body = ('<div class="pair">'
                    f'<figure><img src="{_photo(r["source_path"], out)}" alt="{stem} — orijinal" '
                    'loading="lazy"><figcaption>Orijinal</figcaption></figure>'
                    f'<figure>{scan}<figcaption>Tarama</figcaption></figure></div>')
        else:
            body = scan
        label = "Tam kare" if r["fallback_used"] else f'Güven {r["score"]:.2f}'
        check = " check" if r["needs_review"] else ""
        badge = f'<span class="badge{check}">{label}{" · Kontrol et" if check else ""}</span>'
        cards.append(
            f'<div class="card{check}" data-cat="{_category(r["stem"])}">'
            f'<div class="head"><b>{stem}</b><span>{r["total_ms"]:.0f} ms {badge}</span></div>'
            f"{body}</div>"
        )

    n = len(results)
    avg = sum(r["total_ms"] for r in results) / n if n else 0.0
    full = sum(1 for r in results if r["fallback_used"])
    review = sum(1 for r in results if r["needs_review"])
    # Yalnızca sonuçlarda bulunan kategorilerin düğmesi gösterilir; kullanıcının
    # kendi adlandırdığı fotoğraflar "Diğer" altında toplanır.
    present = {_category(r["stem"]) for r in results}
    buttons = ['<button class="active" data-cat="all">Tümü</button>']
    if review:
        buttons.append(f'<button data-cat="check">Kontrol edilecekler ({review})</button>')
    buttons += [
        f'<button data-cat="{key}">{label}</button>'
        for key, label in CATEGORIES + [("diger", "Diğer")] if key in present
    ]
    page = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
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
  <div class="stat"><span>{review}</span><small>Kontrol Edilecek</small></div>
</div>
<input class="search" type="search" placeholder="Ada göre ara, ör. makbuz 04" aria-label="Fotoğraf ara" autocomplete="off">
<div class="filters">{''.join(buttons)}</div>
<div class="grid">{''.join(cards)}</div>
<p class="empty" hidden>Bu aramaya uyan fotoğraf yok.</p>
<div class="modal" id="modal">
  <div class="stage"><img alt="" draggable="false"></div>
  <div class="toolbar">
    <button data-act="prev" title="Önceki (←)">&#8592;</button>
    <button data-act="out" title="Uzaklaştır (-)">&#8722;</button>
    <span class="zoom">100%</span>
    <button data-act="in" title="Yakınlaştır (+)">+</button>
    <button data-act="reset" title="Sığdır (0)">Sığdır</button>
    <button data-act="next" title="Sonraki (→)">&#8594;</button>
    <span class="title"></span>
    <span class="hint">Tekerlek: yakınlaştır · Sürükle: kaydır · Çift tık: büyüt/sığdır · ESC: kapat</span>
    <button data-act="close" title="Kapat (ESC)">&#10005;</button>
  </div>
</div>
<script>{_SCRIPT}</script>
</body>
</html>
"""
    path = out / "gallery.html"
    path.write_text(page, encoding="utf-8")
    return str(path)
