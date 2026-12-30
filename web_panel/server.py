"""MorphoScan web paneli: belgeleri telefondan ve bilgisayardan tarar.

Program bilgisayarda çalışır; telefon aynı ağdan tarayıcıyla bağlanır. İki cihaz aynı
listeyi görür. Ham fotoğraflar ve taramalar bilgisayarda düz dosya olarak saklanır:

    outputs/panel/ham/         gönderilen fotoğraflar, hiç değiştirilmeden
    outputs/panel/tarama/      siyah-beyaz taramalar
    outputs/panel/silinenler/  panelden silinenler

Belgeyi bulma ve temizleme işini projenin kendi sınıfları yapar (``src/detector.py``,
``src/enhancer.py``). Sunucu standart kütüphaneyle yazılmıştır, ek paket gerekmez.

Kullanım:  python web_panel/server.py [--port 8800] [--yalniz-bu-bilgisayar] [--tarayici-acma]
"""
import argparse
import hmac
import ipaddress
import json
import os
import queue
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

# Bozuk veya kötü niyetli bir dosya belleği doldurmasın (OpenCV yüklenmeden ayarlanmalı).
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "200000000")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.detector import DocumentDetector  # noqa: E402
from src.enhancer import DocumentEnhancer  # noqa: E402
from src.utils import goruntu_okuma, kose_siralama, goruntu_kucultme, goruntu_kaydetme  # noqa: E402

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
        ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff",
        ".heic": "image/heic", ".heif": "image/heif"}
MAX_UPLOAD = 80 * 1024 * 1024
POLL_SECONDS = 20
KEY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # karıştırılan 0/O ve 1/I yok
UNREADABLE = ("Bu dosya görüntü olarak açılamadı. JPG, PNG, WEBP, BMP veya TIFF gönder. "
              "Ham dosya bilgisayara yine de kaydedildi.")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def retry(action, *args):
    """Windows'ta dosya kısa süre başka bir programca (ör. virüs tarayıcı) tutulabilir."""
    for wait in (0.05, 0.1, 0.2, 0.4, None):
        try:
            return action(*args)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


# ----------------------------------------------------------------------
# Fotoğraf listesi
# ----------------------------------------------------------------------


class Library:
    """Fotoğrafların kaydı. Bellekte tutulur, her değişiklikte diske yazılır.

    ``changed`` hem kilittir hem de listeyi bekleyen cihazları uyandırır.
    """

    def __init__(self, root: Path):
        self.root = root
        self.raw, self.scans = root / "ham", root / "tarama"
        self.previews, self.trash = root / "onizleme", root / "silinenler"
        for folder in (self.raw, self.scans, self.previews, self.trash):
            folder.mkdir(parents=True, exist_ok=True)
        self.record = root / "kayitlar.json"
        self.changed = threading.Condition()
        self.jobs: queue.Queue[str] = queue.Queue()
        self.boot, self.version = secrets.token_hex(3), 0
        self.items: dict[str, dict] = {}
        with self.changed:
            self._load()

    def _load(self) -> None:
        if self.record.is_file():
            try:
                self.items = {i["id"]: i for i in json.loads(self.record.read_text(encoding="utf-8"))}
            except (ValueError, KeyError, TypeError):
                retry(os.replace, self.record, self.root / "kayitlar_bozuk.json")
        self.items = {k: i for k, i in self.items.items() if (self.raw / i["raw"]).is_file()}
        # Kaydı olmayan ham dosyalar (yarıda kalan kayıt, elle kopyalanan fotoğraf) da listeye girer.
        known = {i["raw"] for i in self.items.values()}
        for path in sorted(self.raw.iterdir()):
            if path.name not in known and path.suffix.lower() in MIME:
                item = self._new_item(secrets.token_hex(8), path.name, path.name, "Bilgisayar",
                                      path.stat().st_mtime)
                self.items[item["id"]] = item
        for item in self.items.values():
            missing = item["status"] == "done" and not self.scan_path(item).is_file()
            if missing or item["status"] in ("queued", "processing"):
                item["status"] = "queued"
                self.jobs.put(item["id"])
        self._commit()

    @staticmethod
    def _new_item(item_id: str, name: str, raw: str, device: str, created: float) -> dict:
        return {"id": item_id, "name": name, "raw": raw, "device": device, "created": created,
                "status": "queued", "error": "", "mode": "auto", "corners": None, "found": None,
                "score": None, "turn": 0, "size": None, "scan_size": None, "ms": None,
                "rev": 0, "request": 0}

    def _commit(self) -> None:
        """Kilit tutulurken çağrılır: listeyi diske yazar ve bekleyen cihazları uyandırır."""
        self.version += 1
        temp = self.record.with_suffix(".tmp")
        temp.write_text(json.dumps(list(self.items.values()), ensure_ascii=False, indent=1), encoding="utf-8")
        retry(os.replace, temp, self.record)
        self.changed.notify_all()

    def scan_path(self, item: dict) -> Path:
        return self.scans / f"{Path(item['raw']).stem}_tarama.png"

    def preview_path(self, item: dict, kind: str) -> Path:
        return self.previews / f"{item['id']}_{kind}.jpg"

    def get(self, item_id: str) -> dict:
        with self.changed:
            if item_id not in self.items:
                raise ApiError(404, "Bu fotoğraf artık listede yok.")
            return dict(self.items[item_id])

    def liste_alma(self, seen: str) -> dict:
        """Liste; istemci güncel sürümü zaten gördüyse değişiklik olana kadar bekler."""
        with self.changed:
            self.changed.wait_for(lambda: seen != f"{self.boot}-{self.version}", timeout=POLL_SECONDS)
            hidden = ("raw", "request")
            items = [{k: v for k, v in i.items() if k not in hidden} for i in self.items.values()]
            return {"v": f"{self.boot}-{self.version}",
                    "items": sorted(items, key=lambda i: -i["created"])}

    def foto_ekleme(self, item_id: str, name: str, uploaded: Path, device: str) -> None:
        name = Path(name.replace("\\", "/")).name or "foto.jpg"
        stem = re.sub(r"[^\w\- ]+", "_", Path(name).stem).strip(" _")[:60] or "foto"
        prefix = time.strftime("%Y-%m-%d_%H-%M-%S")
        with self.changed:
            if item_id in self.items:  # Bağlantı koptuğu için ikinci kez gönderilen aynı fotoğraf
                return
            base, n = f"{prefix}_{stem}", 2
            # Tarama adı uzantıyı taşımadığından benzersizlik uzantısız ada göre aranır.
            taken = {Path(i["raw"]).stem.lower() for i in self.items.values()}
            taken |= {p.stem.lower() for p in self.raw.iterdir()}
            while base.lower() in taken:
                base, n = f"{prefix}_{stem}_{n}", n + 1
            raw = base + Path(name).suffix.lower()
            retry(os.replace, uploaded, self.raw / raw)
            self.items[item_id] = self._new_item(item_id, name, raw, device, time.time())
            self._commit()
        self.jobs.put(item_id)

    def foto_degistirme(self, item_id: str, quarter_turns: int = 0, **fields) -> None:
        """Köşe veya yön değişikliği; fotoğraf yeniden taranmak üzere sıraya girer."""
        with self.changed:
            if item_id not in self.items:
                raise ApiError(404, "Bu fotoğraf artık listede yok.")
            item = self.items[item_id]
            item.update(fields, status="queued", error="", request=item["request"] + 1,
                        turn=(item["turn"] + quarter_turns) % 4)
            self._commit()
        self.jobs.put(item_id)

    def start(self, item_id: str) -> dict | None:
        with self.changed:
            item = self.items.get(item_id)
            if item is None or item["status"] != "queued":
                return None
            item["status"] = "processing"
            self._commit()
            return dict(item)

    def finish(self, job: dict, result: dict) -> None:
        with self.changed:
            item = self.items.get(job["id"])
            if item is None:  # Tarama sürerken silindi
                for path in (self.scan_path(job), *(self.preview_path(job, k) for k in ("foto", "kucuk"))):
                    path.unlink(missing_ok=True)
            elif item["request"] == job["request"]:  # Arada yeni bir istek gelmediyse
                item.update(result, rev=item["rev"] + 1)
                self._commit()

    def foto_silme(self, ids: list[str]) -> int:
        """Listeden çıkarır; ham dosya ve tarama silinenler klasörüne taşınır."""
        removed = 0
        with self.changed:
            try:
                for item_id in ids:
                    item = self.items.get(item_id)
                    if item is None:
                        continue
                    for path in (self.raw / item["raw"], self.scan_path(item)):
                        if path.is_file():
                            retry(os.replace, path, self.trash / path.name)
                    for kind in ("foto", "kucuk"):
                        self.preview_path(item, kind).unlink(missing_ok=True)
                    del self.items[item_id]
                    removed += 1
            finally:
                self._commit()
        return removed


# ----------------------------------------------------------------------
# Tarama
# ----------------------------------------------------------------------


class Scanner(threading.Thread):
    """Sıradaki fotoğrafları tek tek tarar."""

    def __init__(self, library: Library):
        super().__init__(daemon=True)
        self.library = library
        self.detector, self.enhancer = DocumentDetector(), DocumentEnhancer()

    def run(self) -> None:
        while True:
            job = self.library.start(self.library.jobs.get())
            if job is None:
                continue
            try:
                result = self.foto_tarama(job)
            except Exception as exc:  # Tek bir sorunlu fotoğraf sırayı durdurmamalı.
                if not isinstance(exc, (ValueError, OSError, cv2.error)):
                    traceback.print_exc()
                message = UNREADABLE if isinstance(exc, ValueError) else f"Taranamadı: {exc}"
                result = {"status": "error", "error": message[:300]}
            self.library.finish(job, result)

    def foto_tarama(self, job: dict) -> dict:
        started = time.perf_counter()
        try:
            image = goruntu_okuma(str(self.library.raw / job["raw"]))
        except cv2.error as exc:
            raise ValueError("Görüntü çözülemedi") from exc
        h, w = image.shape[:2]
        limit = np.float32([w - 1, h - 1])
        result = {"status": "done", "error": "", "size": [w, h]}
        goruntu_kaydetme(goruntu_kucultme(image, 1600)[0], str(self.library.preview_path(job, "foto")))

        if job["corners"] is None:
            detection = self.detector.dort_kose_bulma(image)
            result["found"] = not detection["fallback_used"]
            result["score"] = round(max(float(detection["score"]), 0.0), 3)
            corners = kose_siralama(detection["corners"]) / limit if result["found"] else FULL_FRAME
            result["corners"] = np.clip(corners, 0, 1).round(5).tolist()
        corners = np.float32(result.get("corners") or job["corners"]) * limit

        scan = self.enhancer.goruntu_iyilestirme(image, corners)["result_bw"]
        scan = np.ascontiguousarray(np.rot90(scan, -job["turn"]))
        target = self.library.scan_path(job)
        temp = target.with_name(f"{job['id']}_yaziliyor.png")
        goruntu_kaydetme(scan, str(temp))
        retry(os.replace, temp, target)
        goruntu_kaydetme(goruntu_kucultme(scan, 480)[0], str(self.library.preview_path(job, "kucuk")))
        result["scan_size"] = [scan.shape[1], scan.shape[0]]
        result["ms"] = round((time.perf_counter() - started) * 1000)
        return result


FULL_FRAME = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def kose_denetleme(value) -> list[list[float]]:
    """Elle seçilen köşeler: 0-1 arası oranlar, dışbükey ve gözle görülür büyüklükte."""
    try:
        quad = np.array(value, dtype=np.float32)
        if quad.shape != (4, 2) or not np.isfinite(quad).all():
            raise ValueError
    except (TypeError, ValueError):
        raise ApiError(400, "Dört köşe gerekli.") from None
    quad = kose_siralama(np.clip(quad, 0, 1))
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    contour = np.int32(quad * 10000).reshape(-1, 1, 2)
    if sides.min() < 0.02 or cv2.contourArea(quad) < 0.002 or not cv2.isContourConvex(contour):
        raise ApiError(400, "Köşeler düzgün bir dörtgen oluşturmuyor.")
    return quad.round(5).tolist()


# ----------------------------------------------------------------------
# Ağ
# ----------------------------------------------------------------------

_ADAPTERS = r"""
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$up = @{}; Get-NetAdapter -IncludeHidden | Where-Object Status -eq 'Up' | ForEach-Object { $up[[int]$_.ifIndex] = $_ }
$out = @(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $up.ContainsKey([int]$_.InterfaceIndex) } | ForEach-Object {
  $a = $up[[int]$_.InterfaceIndex]; @{ ip = $_.IPAddress; name = $a.Name; about = $a.InterfaceDescription } })
ConvertTo-Json -Compress -InputObject $out
"""
_NOT_LAN = re.compile(r"tunnel|\btun\b|\btap\b|vpn|wireguard|virtualbox|vmware|hyper-v|loopback|miniport", re.I)


def ag_adresi_bulma() -> list[dict]:
    """Telefonun ulaşabileceği adresler, en olası olan başta. VPN ve sanal ağlar atlanır."""
    found = []
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", _ADAPTERS],
                capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW, check=True,
            ).stdout.decode("utf-8", "replace")
            found = [{"ip": a["ip"], "name": a["name"]} for a in json.loads(out or "[]")
                     if not _NOT_LAN.search(f"{a['name']} {a['about']}")]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            pass
    if not found:
        try:
            found = [{"ip": ip, "name": "Ağ"} for ip in socket.gethostbyname_ex(socket.gethostname())[2]]
        except OSError:
            pass
    for address in found:
        # 169.254.x.x: ağ bilgisayara adres vermemiş, bilgisayar kendine geçici bir adres seçmiş.
        address["temporary"] = address["ip"].startswith("169.254.")
    found = [a for a in found if not a["ip"].startswith("127.")]
    return sorted(found, key=lambda a: a["temporary"])


def kare_kod_olusturma(text: str) -> list[str]:
    """QR kodu, satır başına bir 0/1 dizisi (1 = siyah), çevresinde boşlukla birlikte."""
    params = cv2.QRCodeEncoder_Params()
    params.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    code = cv2.QRCodeEncoder.create(params).encode(text)
    code = np.pad(code[np.ix_((code == 0).any(1), (code == 0).any(0))], 4, constant_values=255)
    return ["".join("1" if v == 0 else "0" for v in row) for row in code]


# ----------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------


class PanelServer(ThreadingHTTPServer):
    daemon_threads = True
    # Windows'ta SO_REUSEADDR iki programın aynı kapıyı paylaşmasına izin verir.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address, library: Library, key: str):
        super().__init__(address, Handler)
        self.library, self.key = library, key
        self.login_lock = threading.Lock()

    def handle_error(self, request, client_address):
        # Telefonun ekranı kapanınca bağlantının kopması hata değildir.
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "MorphoScan", ""
    timeout = 60
    server: PanelServer

    def log_message(self, *args) -> None:
        pass

    # ---- Yetki ----

    @property
    def is_local(self) -> bool:
        host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
        return self.client_address[0] == "127.0.0.1" and host in ("127.0.0.1", "localhost")

    def _check_host(self) -> None:
        """Yalnızca IP adresi veya localhost ile açılır; başka bir site kendi alan adını bu
        bilgisayara yönlendirip (DNS rebinding) paneli okuyamaz."""
        try:
            host = urlsplit(f"//{self.headers.get('Host', '')}").hostname or ""
            if host != "localhost":
                ipaddress.ip_address(host)
        except ValueError:
            raise ApiError(403, "Panel yalnızca IP adresiyle açılır.") from None

    def yetki_denetleme(self) -> None:
        cookies = dict(c.strip().split("=", 1) for c in self.headers.get("Cookie", "").split(";") if "=" in c)
        if not self.is_local and not hmac.compare_digest(cookies.get("morphoscan", "").encode(),
                                                          self.server.key.encode()):
            raise ApiError(401, "Bu cihaz henüz bağlanmamış.")

    # ---- Yanıt ----

    def _headers(self, status: int, mime: str, length: int, cache: str = "no-store", extra=()) -> None:
        self.answered = True
        self.send_response(status)
        for name, value in (
            ("Content-Type", mime), ("Content-Length", str(length)), ("Cache-Control", cache),
            ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"),
            ("Referrer-Policy", "no-referrer"), ("Cross-Origin-Resource-Policy", "same-origin"),
            ("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'"),
            *extra,
        ):
            self.send_header(name, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def _json(self, data: dict, status: int = 200, extra=()) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self._headers(status, "application/json; charset=utf-8", len(body), extra=extra)
        self.wfile.write(body)

    def _send_file(self, path: Path, mime: str, name: str = "", cache: str = "no-store") -> None:
        extra = [("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")] if name else []
        try:
            # Dosya gönderim boyunca açık kalırsa Windows aynı anda silinmesine veya
            # yeniden taranmasına izin vermez; bu yüzden önce belleğe alınır.
            data = retry(path.read_bytes)
        except FileNotFoundError:
            raise ApiError(404, "Dosya henüz hazır değil veya silinmiş.") from None
        self._headers(200, mime, len(data), cache, extra)
        self.wfile.write(data)

    # ---- İstek ----

    def do_GET(self) -> None:
        self._handle(self._get)

    def do_POST(self) -> None:
        self._handle(self._post)

    def _handle(self, route) -> None:
        length = self.headers.get("Content-Length", "0")
        self.unread, self.answered = int(length) if length.isdecimal() else 0, False
        try:
            self._check_host()
            route(urlsplit(self.path))
        except ApiError as exc:
            self._discard_body()
            self._json({"error": str(exc)}, exc.status)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception:
            traceback.print_exc()
            self.close_connection = True
            if not self.answered:
                self._json({"error": "Bilgisayarda beklenmeyen bir hata oldu."}, 500)

    def _discard_body(self) -> None:
        """Reddedilen isteğin gövdesi okunmazsa tarayıcı hata mesajını göremez."""
        if self.unread > MAX_UPLOAD:
            self.close_connection = True
            return
        while self.unread > 0:
            chunk = self.rfile.read(min(self.unread, 256 * 1024))
            if not chunk:
                break
            self.unread -= len(chunk)

    def _body(self) -> dict:
        if self.unread > 200_000:
            raise ApiError(413, "İstek çok büyük.")
        data, self.unread = self.rfile.read(self.unread), 0
        try:
            value = json.loads(data or b"{}")
        except ValueError:
            value = None
        if not isinstance(value, dict):
            raise ApiError(400, "Geçersiz istek.")
        return value

    def _get(self, url) -> None:
        query = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        library = self.server.library
        if url.path in STATIC:
            name, mime = STATIC[url.path]
            self._send_file(HERE / "static" / name, mime, cache="no-cache")
            return
        if url.path == "/api/ping":
            self._json({"app": "morphoscan"})
            return
        self.yetki_denetleme()
        if url.path == "/api/liste":
            self._json({**library.liste_alma(query.get("v", "")), "local": self.is_local})
        elif url.path == "/api/baglan":
            self.telefon_baglama()
        elif url.path == "/api/zip":
            self.toplu_indirme(query.get("ids", "").split(","), query.get("ne", "tarama"))
        elif match := re.fullmatch(r"/dosya/([0-9a-f]{16})/(ham|tarama|foto|kucuk)", url.path):
            item, kind = library.get(match[1]), match[2]
            cache = "private, max-age=31536000, immutable" if "v" in query else "no-store"
            if kind == "ham":
                path = library.raw / item["raw"]
                self._send_file(path, MIME[path.suffix.lower()], path.name)
            elif kind == "tarama":
                path = library.scan_path(item)
                self._send_file(path, "image/png", path.name if "indir" in query else "", cache)
            else:
                self._send_file(library.preview_path(item, kind), "image/jpeg", cache=cache)
        else:
            raise ApiError(404, "Sayfa bulunamadı.")

    def _post(self, url) -> None:
        # Başka bir site bu başlığı ekleyemez; böylece panele gizlice istek gönderemez.
        if self.headers.get("X-MorphoScan") != "1":
            raise ApiError(403, "İstek reddedildi.")
        if url.path == "/api/giris":
            self.telefon_girisi()
            return
        self.yetki_denetleme()
        library = self.server.library
        if url.path == "/api/yukle":
            self.foto_yukleme()
        elif url.path == "/api/duzenle":
            data = self._body()
            item = library.get(str(data.get("id", "")))
            if "turn" in data:
                library.foto_degistirme(item["id"], quarter_turns=1)
            elif data.get("mode") == "auto":
                library.foto_degistirme(item["id"], mode="auto", corners=None)
            else:
                library.foto_degistirme(item["id"], mode="manual", corners=kose_denetleme(data.get("corners")))
            self._json({"ok": True})
        elif url.path == "/api/sil":
            ids = self._body().get("ids")
            if not isinstance(ids, list):
                raise ApiError(400, "Geçersiz istek.")
            self._json({"removed": library.foto_silme([str(i) for i in ids])})
        elif url.path == "/api/klasor":
            self._body()
            if not self.is_local or os.name != "nt":
                raise ApiError(403, "Klasör yalnızca panelin çalıştığı bilgisayarda açılabilir.")
            os.startfile(library.root)
            self._json({"ok": True})
        else:
            raise ApiError(404, "Sayfa bulunamadı.")

    def telefon_girisi(self) -> None:
        given = re.sub(r"[^A-Z0-9]", "", str(self._body().get("key", "")).upper())
        with self.server.login_lock:  # Denemeler sıraya girer, yanlış deneme bekletir.
            if not hmac.compare_digest(given.encode(), self.server.key.encode()):
                time.sleep(1)
                raise ApiError(401, "Kod yanlış. Bilgisayardaki panelde yazan kodu gir.")
        cookie = f"morphoscan={self.server.key}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict"
        self._json({"ok": True}, extra=[("Set-Cookie", cookie)])

    def foto_yukleme(self) -> None:
        name = unquote(self.headers.get("X-Dosya-Adi", ""))
        item_id = self.headers.get("X-Yukleme", "")
        size, library = self.unread, self.server.library
        if not re.fullmatch(r"[0-9a-f]{16}", item_id):
            raise ApiError(400, "Geçersiz istek.")
        if Path(name).suffix.lower() not in MIME:
            raise ApiError(415, "Yalnızca fotoğraf gönderilebilir: JPG, PNG, WEBP, BMP veya TIFF.")
        if not 0 < size <= MAX_UPLOAD:
            raise ApiError(413, f"Dosya boş veya {MAX_UPLOAD // 2**20} MB'tan büyük.")
        handle, temp = tempfile.mkstemp(dir=library.root, suffix=".yukleniyor")
        temp = Path(temp)
        try:
            with os.fdopen(handle, "wb") as target:
                while self.unread:
                    chunk = self.rfile.read(min(self.unread, 256 * 1024))
                    if not chunk:
                        raise ConnectionResetError("Gönderim yarıda kaldı")
                    target.write(chunk)
                    self.unread -= len(chunk)
            agent = self.headers.get("User-Agent", "")
            phone = re.search(r"iPhone|iPad|Android|Mobile", agent)
            library.foto_ekleme(item_id, name, temp, "Bilgisayar" if self.is_local else "Telefon" if phone else "Başka cihaz")
        finally:
            temp.unlink(missing_ok=True)
        self._json({"id": item_id}, 201)

    def toplu_indirme(self, ids: list[str], what: str) -> None:
        library = self.server.library
        files = []
        for item in map(library.get, ids):
            if what in ("ham", "hepsi"):
                files.append(("ham/" if what == "hepsi" else "", library.raw / item["raw"]))
            if what in ("tarama", "hepsi") and library.scan_path(item).is_file():
                files.append(("tarama/" if what == "hepsi" else "", library.scan_path(item)))
        if not files:
            raise ApiError(404, "Seçilenler arasında indirilecek dosya yok.")
        handle, temp = tempfile.mkstemp(dir=library.root, suffix=".zip")
        os.close(handle)
        try:
            # Görüntüler zaten sıkıştırılmış olduğundan yeniden sıkıştırılmaz.
            with zipfile.ZipFile(temp, "w", zipfile.ZIP_STORED) as archive:
                for folder, path in files:
                    archive.write(path, folder + path.name)
            name = time.strftime("morphoscan_%Y-%m-%d_%H-%M.zip")
            with open(temp, "rb") as source:
                self._headers(200, "application/zip", os.path.getsize(temp),
                              extra=[("Content-Disposition", f'attachment; filename="{name}"')])
                shutil.copyfileobj(source, self.wfile, 256 * 1024)
        finally:
            retry(os.unlink, temp)

    def telefon_baglama(self) -> None:
        if not self.is_local:
            raise ApiError(403, "Bağlantı kodu yalnızca bilgisayarda gösterilir.")
        key, port = self.server.key, self.server.server_port
        addresses = [] if self.server.server_address[0] == "127.0.0.1" else ag_adresi_bulma()
        for address in addresses:
            address["url"] = f"http://{address['ip']}:{port}"
            # Kod adresin # sonrasında durur: tarayıcı bu bölümü ağ üzerinden göndermez.
            address["qr"] = kare_kod_olusturma(f"{address['url']}/#k={key}")
        self._json({"key": f"{key[:4]}-{key[4:]}", "addresses": addresses})


def kod_olusturma(root: Path) -> str:
    """Telefonların bağlanma kodu; bir kez üretilir, dosya silinirse yenilenir."""
    path = root / "baglanti_kodu.txt"
    key = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    if not re.fullmatch(rf"[{KEY_ALPHABET}]{{8}}", key):
        key = "".join(secrets.choice(KEY_ALPHABET) for _ in range(8))
        path.write_text(key, encoding="utf-8")
    return key


def already_running(port: int) -> bool:
    try:
        # Sistemdeki vekil sunucu (VPN) ayarı yerel adrese uygulanmasın.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/api/ping", timeout=2) as reply:
            return json.loads(reply.read()).get("app") == "morphoscan"
    except (OSError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="MorphoScan web paneli")
    parser.add_argument("--port", type=int, default=8800)
    parser.add_argument("--dosyalar", type=Path, default=ROOT / "outputs" / "panel",
                        help="Fotoğrafların ve taramaların saklandığı klasör")
    parser.add_argument("--yalniz-bu-bilgisayar", action="store_true", help="Telefon bağlantısını kapatır")
    parser.add_argument("--tarayici-acma", action="store_true", help="Tarayıcıyı kendiliğinden açmaz")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    url = f"http://localhost:{args.port}"
    # Aynı klasörü iki sunucu birden yönetmesin: kayıt dosyası açılmadan önce bakılır.
    if already_running(args.port):
        print(f"Panel zaten açık: {url}")
        if not args.tarayici_acma:
            webbrowser.open(url)
        return
    args.dosyalar.mkdir(parents=True, exist_ok=True)
    host = "127.0.0.1" if args.yalniz_bu_bilgisayar else "0.0.0.0"
    try:
        server = PanelServer((host, args.port), None, kod_olusturma(args.dosyalar))
    except OSError:
        raise SystemExit(f"[HATA] {args.port} numaralı kapı başka bir programda. Farklı bir --port dene.")
    server.library = Library(args.dosyalar.resolve())
    Scanner(server.library).start()

    print(f"\nMorphoScan paneli açık: {url}")
    print("Telefonu bağlamak için panelde 'Telefonu bağla' düğmesine bas.")
    print(f"Dosyalar: {server.library.root}")
    print("\nKapatmak için bu pencereyi kapat.\n")
    if not args.tarayici_acma:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
