"""Web paneli: sunucu gerçek bir kapıda açılır ve istekler tarayıcının yaptığı gibi gönderilir."""
import http.client
import io
import json
import secrets
import threading
import time
import zipfile

import cv2
import numpy as np
import pytest

from conftest import make_scene
from web_panel.server import Library, PanelServer, Scanner

KEY = "ABCD2345"
CORNERS = [[150, 190], [730, 150], [790, 1010], [110, 1050]]
SIZE = (900, 1200)


class Client:
    """``host`` başka bir adresse sunucu isteği ağdaki başka bir cihazdan gelmiş sayar."""

    def __init__(self, server, host="127.0.0.1", cookie=""):
        self.port, self.host, self.cookie = server.server_port, host, cookie

    def request(self, method, path, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=40)
        headers = {"Host": f"{self.host}:{self.port}", "Cookie": self.cookie, **headers}
        connection.request(method, path, body, headers)
        reply = connection.getresponse()
        data = reply.read()
        connection.close()
        return reply, data

    def post(self, path, **body):
        reply, data = self.request("POST", path, json.dumps(body), **{"X-MorphoScan": "1"})
        return reply.status, json.loads(data)

    def upload(self, name, data):
        item_id = secrets.token_hex(8)
        reply, _ = self.request("POST", "/api/yukle", data, **{
            "X-MorphoScan": "1", "X-Yukleme": item_id, "X-Dosya-Adi": name})
        return reply.status, item_id

    def item(self, item_id):
        listed = json.loads(self.request("GET", "/api/liste?v=")[1])["items"]
        return next((i for i in listed if i["id"] == item_id), None)

    def scanned(self, item_id):
        for _ in range(300):
            item = self.item(item_id)
            if item["status"] in ("done", "error"):
                return item
            time.sleep(0.1)
        raise AssertionError("Tarama 30 saniyede bitmedi")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    library = Library(tmp_path_factory.mktemp("panel"))
    server = PanelServer(("127.0.0.1", 0), library, KEY)
    Scanner(library).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def photo():
    return cv2.imencode(".jpg", make_scene(CORNERS, size=SIZE))[1].tobytes()


@pytest.fixture(scope="module")
def uploaded(server, photo):
    status, item_id = Client(server).upload("fis.jpg", photo)
    assert status == 201
    return item_id


def test_uploaded_photo_is_scanned_with_the_right_corners(server, photo, uploaded):
    client = Client(server)
    item = client.scanned(uploaded)
    assert item["status"] == "done" and item["found"]
    assert np.abs(np.float32(item["corners"]) * SIZE - CORNERS).max() < 12
    reply, data = client.request("GET", f"/dosya/{uploaded}/tarama")
    scan = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert reply.status == 200 and list(scan.shape[::-1]) == item["scan_size"]
    assert set(np.unique(scan)) == {0, 255}
    # Ham fotoğraf hiç değiştirilmeden saklanır.
    assert client.request("GET", f"/dosya/{uploaded}/ham")[1] == photo


def test_other_devices_need_the_connection_code(server, uploaded):
    phone = Client(server, host="192.168.1.20")
    for path in ("/api/liste?v=", f"/dosya/{uploaded}/tarama", "/api/baglan"):
        assert phone.request("GET", path)[0].status == 401
    assert phone.post("/api/giris", key="WXYZ-9999")[0] == 401
    reply, _ = phone.request("POST", "/api/giris", json.dumps({"key": "abcd-2345"}), **{"X-MorphoScan": "1"})
    assert reply.status == 200
    phone.cookie = reply.getheader("Set-Cookie").split(";")[0]
    assert phone.item(uploaded)
    # Kod yalnızca bilgisayarın kendi ekranında gösterilir.
    assert phone.request("GET", "/api/baglan")[0].status == 403


def test_other_websites_cannot_use_the_panel(server):
    assert Client(server, host="kotu-site.example").request("GET", "/api/liste?v=")[0].status == 403
    assert Client(server).request("POST", "/api/sil", '{"ids": []}')[0].status == 403


def test_corners_can_be_corrected_by_hand(server, photo):
    client = Client(server)
    item_id = client.upload("elle.jpg", photo)[1]
    client.scanned(item_id)
    assert client.post("/api/duzenle", id=item_id, corners=[[0, 0], [1, 1], [1, 0], [0.5, 0.5]])[0] == 400
    corners = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
    assert client.post("/api/duzenle", id=item_id, corners=corners)[0] == 200
    item = client.scanned(item_id)
    assert item["mode"] == "manual" and item["corners"] == corners
    assert np.allclose(item["scan_size"], (SIZE[0] / 2, SIZE[1] / 2), atol=2)


def test_files_that_are_not_photos_do_not_stop_the_queue(server, photo):
    client = Client(server)
    assert client.upload("not.txt", b"merhaba")[0] == 415
    broken = client.upload("bozuk.jpg", b"fotograf degil")[1]
    after = client.upload("saglam.jpg", photo)[1]
    assert client.scanned(broken)["status"] == "error"
    assert client.scanned(after)["status"] == "done"


def test_selected_scans_are_downloaded_together(server, uploaded):
    client = Client(server)
    client.scanned(uploaded)
    reply, data = client.request("GET", f"/api/zip?ne=hepsi&ids={uploaded}")
    assert reply.status == 200
    folders = {name.split("/")[0] for name in zipfile.ZipFile(io.BytesIO(data)).namelist()}
    assert folders == {"ham", "tarama"}


def test_deleted_photo_is_moved_to_the_trash_folder(server, photo):
    client = Client(server)
    item_id = client.upload("silinecek.jpg", photo)[1]
    client.scanned(item_id)
    assert client.post("/api/sil", ids=[item_id]) == (200, {"removed": 1})
    assert client.item(item_id) is None
    trash = sorted(p.name.split("_", 2)[2] for p in server.library.trash.iterdir())
    assert trash == ["silinecek.jpg", "silinecek_tarama.png"]


def test_list_survives_a_restart(server, uploaded):
    Client(server).scanned(uploaded)
    reopened = Library(server.library.root)
    assert reopened.items[uploaded]["name"] == "fis.jpg"
    assert reopened.items[uploaded]["status"] == "done"
