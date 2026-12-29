"""Komut satırının uçtan uca testleri: çıktı klasörleri, galeri ve hatalı girdiler."""
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np
import pytest

import main
from src.utils import goruntu_kaydetme, goruntu_okuma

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
    goruntu_kaydetme(scene_factory(CORNERS, seed=1), str(folder / "makbuz_şubat #1.jpg"))
    goruntu_kaydetme(scene_factory(CORNERS, seed=2), str(folder / "tatil.png"))
    return folder


def test_batch_writes_scans_and_gallery_without_panels(monkeypatch, tmp_path, photos):
    out = tmp_path / "çıktı"
    run(monkeypatch, "--batch", photos, "--output-dir", out)
    assert names(out) == ["gallery.html", "kaynaklar.json", "taramalar"]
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


def test_gallery_can_be_searched_by_name(monkeypatch, tmp_path, photos):
    out = tmp_path / "çıktı"
    run(monkeypatch, "--batch", photos, "--output-dir", out)
    page = (out / "gallery.html").read_text(encoding="utf-8")
    assert page.count('class="search"') == 1 and '<p class="empty" hidden>' in page
    assert r"/\p{M}/gu" in page and r"\\p{" not in page  # Python kaçışı betiği bozmasın


def test_uncertain_scans_are_marked_for_review(monkeypatch, tmp_path, photos, capsys):
    goruntu_kaydetme(np.full((400, 300, 3), 240, np.uint8), str(photos / "duz.png"))
    out = tmp_path / "çıktı"
    run(monkeypatch, "--batch", photos, "--output-dir", out)
    assert "Kontrol edilmeli (1): duz" in capsys.readouterr().out
    page = (out / "gallery.html").read_text(encoding="utf-8")
    assert "Kontrol edilecekler (1)" in page
    assert page.count('class="card check"') == 1 and page.count('class="card"') == 2


def test_low_score_is_reported_even_when_the_photo_was_cropped(monkeypatch, tmp_path, photos, capsys):
    monkeypatch.setattr("src.visualizer.REVIEW_SCORE", 1.1)
    run(monkeypatch, "--image", photos / "tatil.png", "--output-dir", tmp_path / "out")
    assert "yanlış kırpılmış olabilir" in capsys.readouterr().out


def test_batch_collects_the_scans_in_one_pdf(monkeypatch, tmp_path, photos, capsys):
    out = tmp_path / "çıktı"
    run(monkeypatch, "--batch", photos, "--pdf", "--output-dir", out)
    assert "(2 sayfa)" in capsys.readouterr().out
    assert (out / "taramalar.pdf").read_bytes().count(b"/Type /Page ") == 2


def test_single_image_pdf_is_written_next_to_the_scan(monkeypatch, tmp_path, photos):
    run(monkeypatch, "--image", photos / "tatil.png", "--pdf", "--output-dir", tmp_path / "out")
    assert names(tmp_path / "out" / "taramalar") == ["tatil_tarama.pdf", "tatil_tarama.png"]


def test_pdf_that_cannot_be_written_does_not_lose_the_scans(monkeypatch, tmp_path, photos, capsys):
    out = tmp_path / "çıktı"
    (out / "taramalar.pdf").mkdir(parents=True)  # Yazılamayan hedef, açık dosya gibi davranır
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, "--batch", photos, "--pdf", "--output-dir", out)
    assert exc.value.code == 1
    assert "PDF yazılamadı" in capsys.readouterr().out
    assert len(names(out / "taramalar")) == 2 and (out / "gallery.html").is_file()


def test_single_image_writes_only_the_scan(monkeypatch, tmp_path, photos):
    out = tmp_path / "çıktı"
    run(monkeypatch, "--image", photos / "tatil.png", "--output-dir", out)
    assert names(out) == ["kaynaklar.json", "taramalar"]
    assert names(out / "taramalar") == ["tatil_tarama.png"]
    scan = goruntu_okuma(str(out / "taramalar" / "tatil_tarama.png"))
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


def test_same_name_never_overwrites_the_scan_of_another_photo(monkeypatch, tmp_path):
    ocak, subat, out = tmp_path / "ocak", tmp_path / "subat", tmp_path / "out"
    for folder, name, tone in ((ocak, "fis.jpg", 240), (ocak, "Fis.png", 230), (subat, "fis.jpg", 220)):
        goruntu_kaydetme(np.full((400, 300, 3), tone, np.uint8), str(folder / name))
    run(monkeypatch, "--batch", ocak, "--output-dir", out)
    run(monkeypatch, "--batch", subat, "--output-dir", out)
    expected = ["fis_2_tarama.png", "fis_3_tarama.png", "fis_tarama.png"]
    assert [n.lower() for n in names(out / "taramalar")] == expected
    # Aynı klasör yeniden taranınca kopya birikmez, eski çıktılar yenilenir.
    run(monkeypatch, "--batch", ocak, "--output-dir", out)
    assert [n.lower() for n in names(out / "taramalar")] == expected
    # Kayıt dosyası bozulsa bile tarama sürer.
    for broken in ("{", "[1, 2]", "5"):
        (out / "kaynaklar.json").write_text(broken)
        run(monkeypatch, "--batch", ocak, "--output-dir", out)


def test_batch_lists_unsupported_files_and_explains_heic(monkeypatch, tmp_path, photos, capsys):
    for name in ("IMG_0001.HEIC", "notlar.txt", ".gizli", "Thumbs.db"):
        (photos / name).write_bytes(b"x")
    run(monkeypatch, "--batch", photos, "--output-dir", tmp_path / "out")
    printed = capsys.readouterr().out
    assert "Desteklenmeyen dosyalar (2): IMG_0001.HEIC, notlar.txt" in printed
    assert "En Uyumlu" in printed


def test_folder_with_only_heic_files_explains_why_nothing_was_scanned(monkeypatch, tmp_path, capsys):
    (tmp_path / "IMG_0001.heic").write_bytes(b"x")
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, "--batch", tmp_path, "--output-dir", tmp_path / "out")
    assert exc.value.code == 1
    assert "IMG_0001.heic" in capsys.readouterr().out


def test_single_image_reports_score_and_uncropped_photo(monkeypatch, tmp_path, photos, capsys):
    run(monkeypatch, "--image", photos / "tatil.png", "--output-dir", tmp_path / "out")
    printed = capsys.readouterr().out
    assert "Güven Skoru" in printed and "tam kare" not in printed
    goruntu_kaydetme(np.full((400, 300, 3), 240, np.uint8), str(tmp_path / "duz.png"))
    run(monkeypatch, "--image", tmp_path / "duz.png", "--output-dir", tmp_path / "out")
    assert "tam kare" in capsys.readouterr().out


def test_opencv_error_in_one_photo_does_not_stop_the_batch(monkeypatch, tmp_path, photos, capsys):
    original = main.PipelineVisualizer.belge_tarama

    def fail_once(self, image, stem, source=None):
        if stem == "tatil":
            raise cv2.error("bellek yetmedi")
        return original(self, image, stem, source)

    monkeypatch.setattr(main.PipelineVisualizer, "belge_tarama", fail_once)
    run(monkeypatch, "--batch", photos, "--output-dir", tmp_path / "out")
    assert "Atlanan dosyalar (1): tatil.png" in capsys.readouterr().out


def test_interrupted_batch_still_writes_the_gallery(monkeypatch, tmp_path, photos):
    def interrupt_second(path):
        if path.endswith("tatil.png"):
            raise KeyboardInterrupt
        return goruntu_okuma(path)

    monkeypatch.setattr(main, "goruntu_okuma", interrupt_second)
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, "--batch", photos, "--output-dir", tmp_path / "out")
    assert exc.value.code == 130
    assert len(gallery_images(tmp_path / "out" / "gallery.html")) == 2


@pytest.mark.parametrize("mode", ["--batch", "--image"])
def test_output_dir_that_is_a_file_gives_readable_error(monkeypatch, tmp_path, photos, capsys, mode):
    target = tmp_path / "dosya.txt"
    target.write_text("x")
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, mode, photos if mode == "--batch" else photos / "tatil.png",
            "--output-dir", target)
    assert exc.value.code == 1
    assert "Çıktı dizini oluşturulamadı" in capsys.readouterr().out


def test_gallery_fits_phone_screens_and_shows_tiff_originals(monkeypatch, tmp_path, scene_factory):
    folder, out = tmp_path / "girdi", tmp_path / "out"
    goruntu_kaydetme(scene_factory(CORNERS), str(folder / "belge.tif"))
    run(monkeypatch, "--batch", folder, "--output-dir", out)
    page = (out / "gallery.html").read_text(encoding="utf-8")
    assert 'name="viewport"' in page
    assert "belge.tif" not in page and 'src="data:image/jpeg;base64,' in page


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
