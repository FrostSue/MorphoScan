"""Komut satırının uçtan uca testleri: çıktı klasörleri, galeri ve hatalı girdiler."""
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest

import main
from src.utils import load_image, save_image

CORNERS = [[150, 120], [750, 120], [750, 1080], [150, 1080]]


def run(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["main.py", *map(str, args)])
    main.main()


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def gallery_images(page: Path) -> list[Path]:
    """Galeri kartlarındaki görsellerin dosya yolları."""
    links = re.findall(r'<img src="([^"]+)"', page.read_text(encoding="utf-8"))
    return [page.parent / unquote(link) for link in links]


@pytest.fixture
def photos(tmp_path, scene_factory):
    """İçinde iki fotoğraf bulunan, adında Türkçe karakter ve boşluk olan klasör."""
    folder = tmp_path / "Masaüstü fişleri"
    save_image(scene_factory(CORNERS, seed=1), str(folder / "makbuz_şubat #1.jpg"))
    save_image(scene_factory(CORNERS, seed=2), str(folder / "tatil.png"))
    return folder


def test_batch_writes_scans_and_gallery_without_panels(monkeypatch, tmp_path, photos):
    out = tmp_path / "çıktı"
    run(monkeypatch, "--batch", photos, "--output-dir", out)
    assert names(out) == ["gallery.html", "taramalar"]
    assert names(out / "taramalar") == ["makbuz_şubat #1_tarama.png", "tatil_tarama.png"]
    # Panel yokken her kartta orijinal fotoğraf ve tarama bulunur.
    images = gallery_images(out / "gallery.html")
    assert len(images) == 4
    assert all(p.is_file() for p in images), images


def test_batch_with_panel_writes_panels_into_their_own_folder(monkeypatch, tmp_path, photos):
    out = tmp_path / "çıktı"
    run(monkeypatch, "--batch", photos, "--panel", "--output-dir", out)
    assert names(out / "paneller") == ["makbuz_şubat #1_panel.png", "tatil_panel.png"]
    images = gallery_images(out / "gallery.html")
    assert len(images) == 4
    assert all(p.is_file() for p in images), images
    assert {p.parent.name for p in images} == {"taramalar", "paneller"}


def test_gallery_offers_only_categories_that_are_present(monkeypatch, tmp_path, photos):
    out = tmp_path / "çıktı"
    run(monkeypatch, "--batch", photos, "--output-dir", out)
    page = (out / "gallery.html").read_text(encoding="utf-8")
    assert re.findall(r'<button[^>]*data-cat="([^"]+)"', page) == ["all", "makbuz", "diger"]


def test_single_image_color_mode_writes_only_the_scan(monkeypatch, tmp_path, photos):
    out = tmp_path / "çıktı"
    run(monkeypatch, "--image", photos / "tatil.png", "--mode", "color", "--output-dir", out)
    assert names(out) == ["taramalar"]
    assert names(out / "taramalar") == ["tatil_tarama.jpg"]
    scan = load_image(str(out / "taramalar" / "tatil_tarama.jpg"))
    # Sayfa 600x960 piksel; tarama yalnızca sayfayı içermeli.
    assert abs(scan.shape[1] - 600) < 25 and abs(scan.shape[0] - 960) < 25


def test_batch_skips_corrupt_file_and_reports_it(monkeypatch, tmp_path, photos, capsys):
    (photos / "bozuk.jpg").write_bytes(b"yarim inmis dosya")
    out = tmp_path / "çıktı"
    run(monkeypatch, "--batch", photos, "--output-dir", out)
    assert len(names(out / "taramalar")) == 2
    assert (out / "gallery.html").is_file()
    printed = capsys.readouterr().out
    assert "2/3" in printed
    assert "Atlanan dosyalar (1): bozuk.jpg" in printed


def test_batch_fails_when_no_file_can_be_processed(monkeypatch, tmp_path):
    folder = tmp_path / "girdi"
    folder.mkdir()
    (folder / "bozuk.jpg").write_bytes(b"x")
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, "--batch", folder, "--output-dir", tmp_path / "out")
    assert exc.value.code == 1


def test_missing_image_exits_with_readable_error(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, "--image", tmp_path / "yok.jpg", "--output-dir", tmp_path / "out")
    assert exc.value.code == 1
    assert "bulunamadı" in capsys.readouterr().out


def test_image_and_batch_cannot_be_combined(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, "--image", "a.jpg", "--batch", tmp_path)
    assert exc.value.code == 2


def test_same_name_with_different_extension_keeps_both_outputs(monkeypatch, tmp_path):
    folder, out = tmp_path / "girdi", tmp_path / "out"
    page = np.full((400, 300, 3), 240, np.uint8)
    for name in ("fis.jpg", "fis.png", "fatura.png"):
        save_image(page, str(folder / name))
    run(monkeypatch, "--batch", folder, "--output-dir", out)
    assert names(out / "taramalar") == ["fatura_tarama.png", "fis_jpg_tarama.png", "fis_png_tarama.png"]


def test_output_names_stay_unique_when_the_suffixed_name_is_taken():
    files = [Path("Fis.jpg"), Path("fis.png"), Path("fis_jpg.png")]
    stems = main.output_stems(files)
    assert stems == ["Fis_jpg_2", "fis_png", "fis_jpg"]
    assert len({s.lower() for s in stems}) == 3


def test_output_can_be_redirected_to_a_file_on_turkish_windows(tmp_path, photos):
    """``python main.py ... > log.txt``: cp1254 ok ve onay işaretlerini yazamaz."""
    log = tmp_path / "log.txt"
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1254"}
    with log.open("wb") as stream:
        done = subprocess.run(
            [sys.executable, main.__file__, "--image", str(photos / "tatil.png"),
             "--output-dir", str(tmp_path / "out")],
            stdout=stream, stderr=subprocess.PIPE, env=env,
        )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert "[✓] Tamamlandı" in log.read_text(encoding="utf-8")
