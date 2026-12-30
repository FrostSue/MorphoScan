"use strict";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const clamp = (v, low, high) => Math.min(Math.max(v, low), high);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name in node) node[name] = value;
    else node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

// ---------------------------------------------------------------- Sunucu

class RequestError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function api(path, options = {}) {
  let reply;
  try {
    reply = await fetch(path, options);
  } catch {
    throw new RequestError(0, "Bilgisayara ulaşılamıyor. Panelin açık olduğundan emin ol.");
  }
  const data = await reply.json().catch(() => ({}));
  if (reply.status === 401 && path !== "/api/giris") showLogin();
  if (!reply.ok) throw new RequestError(reply.status, data.error || "İşlem tamamlanamadı.");
  return data;
}

const post = (path, body = {}) => api(path, {
  method: "POST",
  headers: { "X-MorphoScan": "1", "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/** Kullanıcının başlattığı işi yürütür; hata olursa gösterir, düğmeyi o sırada kilitler. */
async function run(button, action) {
  if (button) button.disabled = true;
  try {
    await action();
  } catch (error) {
    toast(error.message);
  } finally {
    if (button) button.disabled = false;
  }
}

let toastTimer;
function toast(message) {
  const box = $("toast");
  box.textContent = message;
  // Popover en üst katmanda durur; açık bir pencerenin arkasında kalmaz.
  if (box.showPopover) {
    if (box.matches(":popover-open")) box.hidePopover();
    box.showPopover();
  }
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (box.hidePopover ? box.hidePopover() : (box.textContent = "")), 5000);
}

// ---------------------------------------------------------------- Liste

const PROCESSING = { queued: "Sırada", processing: "Taranıyor" };
const FILTERS = {
  all: ["Hepsi", () => true],
  look: ["Elle bakılacaklar", (i) => needsLook(i)],
  phone: ["Telefondan", (i) => i.device === "Telefon"],
  computer: ["Bilgisayardan", (i) => i.device === "Bilgisayar"],
};
let items = [], version = "", isLocal = false, filter = "all", pollRun = 0, pollAbort = null;
const selected = new Set(), cards = new Map();

const needsLook = (i) => i.status === "error" || (i.mode === "auto" && i.found === false);
const visibleItems = () => items.filter(FILTERS[filter][1]);
const fileUrl = (i, kind) => `/dosya/${i.id}/${kind}?v=${i.rev}`;
const title = (i) => (/^image\.(jpe?g|png)$/i.test(i.name) ? "Kamera fotoğrafı" : i.name);

function when(seconds) {
  const date = new Date(seconds * 1000);
  const time = date.toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" });
  if (date.toDateString() === new Date().toDateString()) return `bugün ${time}`;
  return `${date.toLocaleDateString("tr-TR", { day: "numeric", month: "short" })} ${time}`;
}

async function poll() {
  const mine = ++pollRun;
  pollAbort?.abort();
  while (mine === pollRun) {
    pollAbort = new AbortController();
    const timer = setTimeout(() => pollAbort.abort(), 35000);
    try {
      const data = await api(`/api/liste?v=${version}`, { signal: pollAbort.signal });
      if (mine !== pollRun) return;
      $("offline").hidden = true;
      if (data.v !== version) {
        ({ v: version, items, local: isLocal } = data);
        renderAll();
      }
    } catch (error) {
      if (mine !== pollRun || error.status === 401) return;
      $("offline").hidden = false;
      await sleep(2000);
    } finally {
      clearTimeout(timer);
    }
  }
}

function renderAll() {
  $("login").hidden = true;
  $("panel").hidden = false;
  $("connect").hidden = $("open-folder").hidden = !isLocal;
  const ids = new Set(items.map((i) => i.id));
  for (const id of selected) if (!ids.has(id)) selected.delete(id);
  renderFilters();
  renderGrid();
  renderSelection();
  renderDetail();
}

function renderFilters() {
  const box = $("filters");
  box.hidden = !items.length;
  const all = visibleItems();
  const everySelected = all.length > 0 && all.every((i) => selected.has(i.id));
  const buttons = Object.entries(FILTERS).map(([key, [label, test]]) => [key, label, items.filter(test).length])
    .filter(([key, , count]) => key === "all" || key === filter || count > 0)
    .map(([key, label, count]) => el("button", {
      type: "button", textContent: `${label} (${count})`, "aria-pressed": String(key === filter),
      onclick: () => { filter = key; renderFilters(); renderGrid(); },
    }));
  buttons.push(el("button", {
    type: "button", className: "select-all", textContent: everySelected ? "Seçimi bırak" : "Tümünü seç", disabled: !all.length,
    onclick: () => {
      for (const i of all) everySelected ? selected.delete(i.id) : selected.add(i.id);
      renderFilters(); renderGrid(); renderSelection();
    },
  }));
  box.replaceChildren(...buttons);
}

function makeCard(id) {
  const image = el("img", { alt: "", loading: "lazy" });
  const state = el("span", { className: "state" });
  const thumb = el("button", { type: "button", className: "thumb", onclick: () => openDetail(id) }, image, state);
  const check = el("input", {
    type: "checkbox",
    onchange: () => { check.checked ? selected.add(id) : selected.delete(id); renderFilters(); renderGrid(); renderSelection(); },
  });
  const name = el("b"), meta = el("span"), attention = el("span", { className: "attention" });
  const root = el("article", { className: "card" }, thumb,
    el("label", { className: "check" }, check), el("div", { className: "card-text" }, name, meta, attention));
  return { root, image, state, thumb, check, name, meta, attention };
}

function renderGrid() {
  const shown = visibleItems();
  for (const [id, card] of cards) if (!items.some((i) => i.id === id)) { card.root.remove(); cards.delete(id); }
  shown.forEach((item, index) => {
    if (!cards.has(item.id)) cards.set(item.id, makeCard(item.id));
    const c = cards.get(item.id), label = title(item);
    const source = item.rev && item.scan_size ? fileUrl(item, "kucuk") : "";
    if (source && c.image.getAttribute("src") !== source) c.image.src = source;
    c.image.hidden = !source;
    c.image.classList.toggle("stale", item.status !== "done");
    c.state.textContent = PROCESSING[item.status] || (item.status === "error" ? "Açılamadı" : "");
    c.state.hidden = !c.state.textContent;
    c.thumb.setAttribute("aria-label", `${label}, aç`);
    c.check.setAttribute("aria-label", `${label}, seç`);
    c.check.checked = selected.has(item.id);
    c.root.classList.toggle("selected", c.check.checked);
    c.name.textContent = label;
    c.meta.textContent = `${item.device}, ${when(item.created)}`;
    c.attention.textContent = item.status === "error" ? "Bu dosya taranamadı" : "Kenar bulunamadı, elle seç";
    c.attention.hidden = !needsLook(item);
    const grid = $("grid");
    if (grid.children[index] !== c.root) grid.insertBefore(c.root, grid.children[index] || null);
  });
  while ($("grid").children.length > shown.length) $("grid").lastElementChild.remove();
  $("empty").hidden = shown.length > 0;
  $("empty").textContent = items.length ? "Bu bölümde fotoğraf yok."
    : isLocal ? "Henüz fotoğraf yok. Buradan ekle veya Telefonu bağla düğmesiyle telefonundan gönder."
      : "Henüz fotoğraf yok. Çektiğin veya seçtiğin fotoğraf burada taranır ve bilgisayara kaydedilir.";
}

function renderSelection() {
  $("selection").hidden = !selected.size;
  $("selection-count").textContent = `${selected.size} fotoğraf seçili`;
  $("get-scans").disabled = !items.some((i) => selected.has(i.id) && i.status === "done");
}

function download(url) {
  const link = el("a", { href: url, download: "" });
  document.body.append(link);
  link.click();
  link.remove();
}

function downloadSelected(kind) {
  const chosen = items.filter((i) => selected.has(i.id) && (kind === "ham" || i.status === "done"));
  if (chosen.length === 1) download(kind === "ham" ? `/dosya/${chosen[0].id}/ham` : `/dosya/${chosen[0].id}/tarama?indir`);
  else download(`/api/zip?ne=${kind}&ids=${chosen.map((i) => i.id).join(",")}`);
}

function askDelete(ids) {
  $("confirm-title").textContent = ids.length === 1 ? "Bu fotoğraf silinsin mi?" : `${ids.length} fotoğraf silinsin mi?`;
  $("confirm-text").textContent = "Listeden iki cihazda da kalkar. Ham fotoğraf ve tarama, bilgisayardaki silinenler klasörüne taşınır.";
  $("confirm-ok").onclick = () => run($("confirm-ok"), async () => {
    await post("/api/sil", { ids });
    $("confirm").close();
  });
  $("confirm").showModal();
}

// ---------------------------------------------------------------- Gönderme

const EXTENSIONS = { "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/bmp": ".bmp", "image/tiff": ".tif", "image/heic": ".heic", "image/heif": ".heif" };
let uploads = [], sending = false;

const newId = () => [...crypto.getRandomValues(new Uint8Array(8))].map((b) => b.toString(16).padStart(2, "0")).join("");

function addFiles(files) {
  if ($("panel").hidden) return;
  for (const file of files) {
    let name = file.name || "foto";
    if (!/\.[a-z0-9]{2,5}$/i.test(name)) name += EXTENSIONS[file.type] || "";
    uploads.push({ id: newId(), file, name, state: "waiting", sent: 0, error: "" });
  }
  sendNext();
}

/** Tek tek gönderir. Bağlantı koparsa aynı kimlikle yeniden dener; sunucu ikinci kopyayı almaz. */
async function sendNext() {
  if (sending) return;
  sending = true;
  for (let job; (job = uploads.find((u) => u.state === "waiting"));) {
    job.state = "sending";
    for (let attempt = 1; job.state === "sending"; attempt++) {
      try {
        await send(job);
        job.state = "done";
      } catch (error) {
        if (error.status || attempt === 4) Object.assign(job, { state: "failed", error: error.message });
        else await sleep(attempt * 1500);
      }
    }
    job.sent = 0;
    if (job.state === "done") job.file = null;
    renderUploads();
  }
  sending = false;
  await sleep(1500);
  if (!sending) { uploads = uploads.filter((u) => u.state !== "done"); renderUploads(); }
}

function send(job) {
  return new Promise((done, fail) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/api/yukle");
    request.setRequestHeader("X-MorphoScan", "1");
    request.setRequestHeader("X-Yukleme", job.id);
    request.setRequestHeader("X-Dosya-Adi", encodeURIComponent(job.name));
    request.upload.onprogress = (e) => { job.sent = e.loaded / (e.total || 1); renderUploads(); };
    request.onload = () => {
      if (request.status === 201) { done(); return; }
      if (request.status === 401) showLogin();
      let message = "Gönderilemedi.";
      try { message = JSON.parse(request.responseText).error || message; } catch { /* yanıt boş olabilir */ }
      fail(new RequestError(request.status, message));
    };
    request.onerror = () => fail(new RequestError(0, "Bağlantı koptu."));
    request.send(job.file);
    renderUploads();
  });
}

function renderUploads() {
  const box = $("uploads"), failed = uploads.filter((u) => u.state === "failed");
  const active = uploads.filter((u) => u.state !== "failed"), done = active.filter((u) => u.state === "done").length;
  box.hidden = !uploads.length;
  const parts = [];
  if (active.length) {
    const text = done === active.length ? `${done} fotoğraf bilgisayara gönderildi`
      : `${active.length} fotoğraftan ${done} tanesi gönderildi`;
    const sent = done + active.reduce((sum, u) => sum + (u.state === "sending" ? u.sent : 0), 0);
    parts.push(el("p", { textContent: text }), el("progress", { max: active.length, value: sent, "aria-label": text }));
  }
  for (const job of failed) {
    parts.push(el("div", { className: "failed" },
      el("p", {}, el("b", { textContent: job.name }), el("br"), job.error),
      el("button", { type: "button", textContent: "Tekrar dene", onclick: () => { job.state = "waiting"; sendNext(); renderUploads(); } }),
      el("button", { type: "button", textContent: "Kaldır", onclick: () => { uploads = uploads.filter((u) => u !== job); renderUploads(); } })));
  }
  box.replaceChildren(...parts);
}

// ---------------------------------------------------------------- Yakınlaştırma

/** Görseli alana sığdırır; tekerlek, iki parmak, çift dokunma ve sürüklemeyle gezdirir. */
class Viewer {
  constructor(stage, content) {
    Object.assign(this, { stage, content, w: 0, h: 0, locked: false, points: new Map(), lastTap: null });
    this.reset();
    new ResizeObserver(() => this.fit()).observe(stage);
    stage.addEventListener("wheel", (e) => {
      if (this.locked) return;
      e.preventDefault();
      this.zoom(Math.exp(-clamp(e.deltaY, -120, 120) * 0.0025), e.clientX, e.clientY);
    }, { passive: false });
    stage.addEventListener("pointerdown", (e) => this.down(e));
    stage.addEventListener("pointermove", (e) => this.move(e));
    for (const type of ["pointerup", "pointercancel"]) stage.addEventListener(type, (e) => this.up(e));
  }

  setSize(w, h) {
    if (w === this.w && h === this.h) return;
    Object.assign(this, { w, h });
    this.reset();
    this.fit();
  }

  fit() {
    const { clientWidth: sw, clientHeight: sh } = this.stage;
    if (!this.w || !sw || !sh) return;
    const margin = this.locked ? 28 : 0;  // Köşe tutamaçları kenarda kesilmesin.
    const k = Math.min((sw - 2 * margin) / this.w, (sh - 2 * margin) / this.h);
    this.content.style.width = `${this.w * k}px`;
    this.content.style.height = `${this.h * k}px`;
    this.apply();
  }

  reset() { this.scale = 1; this.x = this.y = 0; this.apply(); }

  apply() {
    const limit = (size, view) => Math.max((size * this.scale - view) / 2, 0);
    const mx = limit(this.content.offsetWidth, this.stage.clientWidth), my = limit(this.content.offsetHeight, this.stage.clientHeight);
    this.x = clamp(this.x, -mx, mx);
    this.y = clamp(this.y, -my, my);
    this.content.style.transform = `translate(${this.x}px, ${this.y}px) scale(${this.scale})`;
  }

  zoom(factor, clientX, clientY) {
    const box = this.stage.getBoundingClientRect(), next = clamp(this.scale * factor, 1, 10), k = next / this.scale;
    const px = clientX - box.left - box.width / 2, py = clientY - box.top - box.height / 2;
    this.x = px - (px - this.x) * k;
    this.y = py - (py - this.y) * k;
    this.scale = next;
    this.apply();
  }

  down(e) {
    if (this.locked || e.button > 0) return;
    this.stage.setPointerCapture(e.pointerId);
    this.points.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.start = { x: e.clientX, y: e.clientY };
    this.moved = this.points.size > 1;
  }

  move(e) {
    const last = this.points.get(e.pointerId);
    if (!last || this.locked) return;
    const now = { x: e.clientX, y: e.clientY };
    if (Math.hypot(now.x - this.start.x, now.y - this.start.y) > 8) this.moved = true;
    if (this.points.size === 1) {
      this.x += now.x - last.x;
      this.y += now.y - last.y;
      this.apply();
    } else {
      const other = [...this.points].find(([id]) => id !== e.pointerId)[1];
      const before = Math.hypot(last.x - other.x, last.y - other.y), after = Math.hypot(now.x - other.x, now.y - other.y);
      this.x += (now.x - last.x) / 2;
      this.y += (now.y - last.y) / 2;
      if (before > 0) this.zoom(after / before, (now.x + other.x) / 2, (now.y + other.y) / 2);
    }
    this.points.set(e.pointerId, now);
  }

  up(e) {
    if (!this.points.delete(e.pointerId) || this.moved || e.type === "pointercancel") return;
    const tap = { time: e.timeStamp, x: e.clientX, y: e.clientY }, last = this.lastTap;
    this.lastTap = tap;
    if (last && tap.time - last.time < 350 && Math.hypot(tap.x - last.x, tap.y - last.y) < 30) {
      this.lastTap = null;
      if (this.scale > 1) this.reset();
      else this.zoom(3, tap.x, tap.y);
    }
  }
}

// ---------------------------------------------------------------- Ayrıntı penceresi

const detail = $("detail"), polygon = document.querySelector("#outline polygon");
const photoView = new Viewer($("photo-stage"), $("photo-content")), scanView = new Viewer($("scan-stage"), $("scan-content"));
let current = null, editing = null;
const FULL = [[0, 0], [1, 0], [1, 1], [0, 1]];
const CORNER_NAMES = ["Sol üst", "Sağ üst", "Sağ alt", "Sol alt"];
const handles = CORNER_NAMES.map((name) => el("button", { type: "button", className: "handle", "aria-label": `${name} köşe, ok tuşlarıyla taşı` }));
$("photo-content").append(...handles);

const currentItem = () => items.find((i) => i.id === current);

function openDetail(id) {
  current = id;
  detail.classList.remove("show-photo");
  if (!detail.open) {
    detail.showModal();
    history.pushState({ detail: true }, "");  // Telefonun geri tuşu pencereyi kapatsın.
  }
  photoView.reset();
  scanView.reset();
  renderDetail();
}

function closeDetail() {
  if (!current) return;  // Kapanma sürerken ikinci kez geri gidilmesin.
  current = null;
  if (history.state?.detail) history.back();
  else hideDetail();
}

function hideDetail() {
  stopEditing();
  current = null;
  if (detail.open) detail.close();
}

function setImage(image, url) {
  if (!url) image.removeAttribute("src");
  else if (image.getAttribute("src") !== url) image.src = url;
}

function renderDetail() {
  if (!current) return;
  const item = currentItem();
  if (!item) { closeDetail(); return; }
  const busy = PROCESSING[item.status], ready = item.status === "done", hasPhoto = Boolean(item.size && item.rev);
  $("detail-title").textContent = title(item);
  const facts = [`${item.device}, ${when(item.created)}`];
  if (item.size) facts.push(`${item.size[0]}×${item.size[1]}`);
  if (item.mode === "manual") facts.push("köşeler elle seçildi");
  else if (item.found && item.score !== null) facts.push(`güven ${item.score.toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`);
  $("detail-meta").textContent = facts.join(" · ");
  $("detail-note").hidden = Boolean(busy) || !needsLook(item);
  $("detail-note").textContent = item.status === "error" ? item.error
    : "Belgenin kenarı güvenle bulunamadı, bu yüzden fotoğraf kırpılmadan tarandı. Köşeleri düzelt düğmesiyle kendin seçebilirsin.";

  setImage($("photo"), hasPhoto ? fileUrl(item, "foto") : "");
  setImage($("scan"), item.scan_size && item.rev ? fileUrl(item, "tarama") : "");
  if (item.size) photoView.setSize(...item.size);
  if (item.scan_size) scanView.setSize(...item.scan_size);
  $("busy").hidden = ready;
  $("busy").textContent = busy ? `${busy}…` : "Tarama yok";
  if (!editing) drawCorners(item.corners);

  const shown = visibleItems(), index = shown.findIndex((i) => i.id === current);
  $("detail-prev").disabled = index <= 0;
  $("detail-next").disabled = index < 0 || index >= shown.length - 1;
  $("get-scan").href = `/dosya/${item.id}/tarama?indir`;
  $("open-scan").href = fileUrl(item, "tarama");
  $("get-raw").href = `/dosya/${item.id}/ham`;
  for (const id of ["get-scan", "open-scan"]) $(id).setAttribute("aria-disabled", String(!ready));
  $("edit").disabled = !hasPhoto;
  $("turn").disabled = !ready;
}

function step(direction) {
  const shown = visibleItems(), next = shown[shown.findIndex((i) => i.id === current) + direction];
  if (next && !editing) openDetail(next.id);
}

function showPhoto(on) {
  detail.classList.toggle("show-photo", on);
  $("tab-photo").setAttribute("aria-pressed", String(on));
  $("tab-scan").setAttribute("aria-pressed", String(!on));
}

// ---------------------------------------------------------------- Köşe düzeltme

function drawCorners(corners) {
  const visible = Boolean(corners);
  polygon.setAttribute("points", visible ? corners.map((c) => c.join(",")).join(" ") : "");
  if (visible) corners.forEach(([x, y], n) => { handles[n].style.left = `${x * 100}%`; handles[n].style.top = `${y * 100}%`; });
}

function startEditing() {
  editing = { corners: structuredClone(currentItem().corners || FULL), drag: null };
  detail.classList.add("editing");
  $("view-actions").hidden = true;
  $("edit-actions").hidden = false;
  photoView.locked = true;
  photoView.reset();
  photoView.fit();
  drawCorners(editing.corners);
}

function stopEditing() {
  if (!editing) return;
  editing = null;
  detail.classList.remove("editing");
  $("view-actions").hidden = false;
  $("edit-actions").hidden = true;
  $("loupe").hidden = true;
  photoView.locked = false;
  photoView.fit();
  drawCorners(currentItem()?.corners);
}

function moveCorner(n, x, y) {
  editing.corners[n] = [clamp(x, 0, 1), clamp(y, 0, 1)];
  drawCorners(editing.corners);
}

function pointer(e) {
  const box = $("photo-content").getBoundingClientRect();
  return [(e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height, box];
}

const photoStage = $("photo-stage");
photoStage.addEventListener("pointerdown", (e) => {
  if (!editing || editing.drag || e.button > 0) return;
  // En yakın köşe tutulur ve parmakla aradaki uzaklık korunur; parmak köşeyi örtmez.
  const [x, y, box] = pointer(e);
  const distance = ([cx, cy]) => Math.hypot((cx - x) * box.width, (cy - y) * box.height);
  const n = editing.corners.reduce((best, c, i) => (distance(c) < distance(editing.corners[best]) ? i : best), 0);
  editing.drag = { n, id: e.pointerId, dx: editing.corners[n][0] - x, dy: editing.corners[n][1] - y };
  photoStage.setPointerCapture(e.pointerId);
  drawLoupe(n);
});
photoStage.addEventListener("pointermove", (e) => {
  const drag = editing?.drag;
  if (!drag || drag.id !== e.pointerId) return;
  const [x, y] = pointer(e);
  moveCorner(drag.n, x + drag.dx, y + drag.dy);
  drawLoupe(drag.n);
});
for (const type of ["pointerup", "pointercancel"]) {
  photoStage.addEventListener(type, (e) => {
    if (editing?.drag?.id !== e.pointerId) return;
    editing.drag = null;
    $("loupe").hidden = true;
  });
}
handles.forEach((handle, n) => handle.addEventListener("keydown", (e) => {
  const way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (!way || !editing) return;
  e.preventDefault();
  const amount = e.shiftKey ? 0.02 : 0.002;
  moveCorner(n, editing.corners[n][0] + way[0] * amount, editing.corners[n][1] + way[1] * amount);
}));

function drawLoupe(n) {
  const canvas = $("loupe"), g = canvas.getContext("2d"), image = $("photo");
  if (!image.naturalWidth) return;
  const [x, y] = editing.corners[n], size = canvas.width, w = image.naturalWidth, h = image.naturalHeight;
  const k = size / (Math.max(w, h) / 9);  // Büyütecin içinde uzun kenarın dokuzda biri görünür.
  canvas.hidden = false;
  canvas.classList.toggle("right", x < 0.5);
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.fillStyle = "#1f2529";
  g.fillRect(0, 0, size, size);
  g.setTransform(k, 0, 0, k, size / 2 - x * w * k, size / 2 - y * h * k);
  g.drawImage(image, 0, 0);
  g.strokeStyle = "#00a651";
  g.lineWidth = 4 / k;
  g.beginPath();
  editing.corners.forEach(([cx, cy], i) => g[i ? "lineTo" : "moveTo"](cx * w, cy * h));
  g.closePath();
  g.stroke();
}

async function applyEdit(body) {
  const id = current;
  await post("/api/duzenle", { id, ...body });
  stopEditing();
  showPhoto(false);
}

// ---------------------------------------------------------------- Telefonu bağlama

function qrImage(rows) {
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg"), path = document.createElementNS(ns, "path");
  svg.setAttribute("viewBox", `0 0 ${rows.length} ${rows.length}`);
  svg.setAttribute("shape-rendering", "crispEdges");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Bağlantı QR kodu");
  let d = "";
  rows.forEach((row, y) => { for (const run of row.matchAll(/1+/g)) d += `M${run.index} ${y}h${run[0].length}v1h-${run[0].length}z`; });
  path.setAttribute("d", d);
  svg.append(path);
  return svg;
}

async function showConnect() {
  const body = $("connect-body");
  body.replaceChildren(el("p", { textContent: "Ağ adresine bakılıyor…" }));
  if (!$("connect-dialog").open) $("connect-dialog").showModal();
  let info;
  try {
    info = await api("/api/baglan");
  } catch (error) {
    body.replaceChildren(el("p", { className: "error", textContent: error.message }));
    return;
  }
  const parts = [];
  if (!info.addresses.length) {
    parts.push(el("p", { className: "note", textContent: "Bilgisayar şu an telefonun ulaşabileceği bir ağa bağlı değil. Wi-Fi'a bağlanıp Yeniden bak düğmesine bas." }));
  } else {
    parts.push(el("ol", {},
      el("li", { textContent: "Telefon ve bilgisayar aynı Wi-Fi ağında olsun. Bilgisayarı telefonun erişim noktasına bağlamak da olur." }),
      el("li", { textContent: "Telefonun kamerasıyla QR kodu okut ve çıkan bağlantıyı aç." })));
    for (const a of info.addresses) {
      const text = el("div", {}, el("b", { textContent: a.name }), el("code", { textContent: a.url }));
      if (a.temporary) text.append(el("p", { className: "note", textContent: "Ağ bu bilgisayara adres vermemiş, bu yüzden telefon buraya ulaşamayabilir. Açılmazsa Wi-Fi'ı kapatıp aç ve Yeniden bak düğmesine bas." }));
      parts.push(el("div", { className: "address" }, qrImage(a.qr), text));
    }
    parts.push(el("p", {}, "QR kod okunmazsa adresi telefona elle yaz. Bağlantı kodu: ", el("span", { className: "code", textContent: info.key })));
    parts.push(el("small", { textContent: "Bu kodu bilen ve aynı ağda olan herkes fotoğraflarını görebilir. Kalabalık bir ağda, örneğin okul Wi-Fi'ında, telefonun kendi erişim noktasını kullan." }));
  }
  body.replaceChildren(el("div", { className: "connect" }, ...parts));
}

function showLogin(message = "") {
  pollRun++;
  $("panel").hidden = true;
  $("selection").hidden = true;
  hideDetail();
  $("login").hidden = false;
  $("login-error").textContent = message;
}

async function logIn(key) {
  await post("/api/giris", { key });
  version = "";
  poll();
}

// ---------------------------------------------------------------- Olaylar

$("login-form").onsubmit = (e) => {
  e.preventDefault();
  run(e.submitter, () => logIn($("code").value).catch((error) => { $("login-error").textContent = error.message; }));
};
for (const id of ["camera", "files"]) $(id).onchange = (e) => { addFiles([...e.target.files]); e.target.value = ""; };
document.addEventListener("paste", (e) => { if (e.clipboardData?.files.length) addFiles([...e.clipboardData.files]); });

const hasFiles = (e) => e.dataTransfer?.types.includes("Files");
document.addEventListener("dragover", (e) => { if (hasFiles(e)) { e.preventDefault(); $("drop").hidden = $("panel").hidden; } });
document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("drop").hidden = true; });
document.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  $("drop").hidden = true;
  addFiles([...e.dataTransfer.files]);
});

$("connect").onclick = $("connect-again").onclick = showConnect;
$("open-folder").onclick = (e) => run(e.target, () => post("/api/klasor"));
$("get-scans").onclick = () => downloadSelected("tarama");
$("get-raws").onclick = () => downloadSelected("ham");
$("delete-selected").onclick = () => askDelete([...selected]);
$("clear-selection").onclick = () => { selected.clear(); renderFilters(); renderGrid(); renderSelection(); };

$("detail-close").onclick = closeDetail;
detail.addEventListener("cancel", (e) => { e.preventDefault(); editing ? stopEditing() : closeDetail(); });
window.addEventListener("popstate", hideDetail);
$("detail-prev").onclick = () => step(-1);
$("detail-next").onclick = () => step(1);
detail.addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "ArrowRight") step(1);
});
$("tab-scan").onclick = () => showPhoto(false);
$("tab-photo").onclick = () => showPhoto(true);
$("turn").onclick = (e) => run(e.target, () => post("/api/duzenle", { id: current, turn: 1 }));
$("delete-one").onclick = () => askDelete([current]);
$("edit").onclick = startEditing;
$("edit-cancel").onclick = stopEditing;
$("edit-full").onclick = () => { editing.corners = structuredClone(FULL); drawCorners(editing.corners); };
$("edit-auto").onclick = (e) => run(e.target, () => applyEdit({ mode: "auto" }));
$("edit-apply").onclick = (e) => run(e.target, () => applyEdit({ corners: editing.corners }));
for (const button of document.querySelectorAll("[data-close]")) button.onclick = () => button.closest("dialog").close();

window.addEventListener("beforeunload", (e) => { if (sending) e.preventDefault(); });
// Telefon uykudan dönünce eski bağlantı ölü olabilir; liste hemen yenilenir.
document.addEventListener("visibilitychange", () => { if (!document.hidden && $("login").hidden) poll(); });

// Panel zaten açıkken QR kod yeniden okutulursa yalnızca adresin # bölümü değişir.
window.addEventListener("hashchange", () => { if (location.hash.startsWith("#k=")) location.reload(); });
const key = new URLSearchParams(location.hash.slice(1)).get("k");
history.replaceState(null, "", location.pathname);  // Kod adres çubuğunda ve geçmişte kalmasın.
if (key) logIn(key).catch((error) => showLogin(error.message));
else poll();
