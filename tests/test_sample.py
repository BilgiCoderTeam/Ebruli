import pytest

pytest.importorskip("torch")

from ebruli.cli import main  # noqa: E402
from ebruli.sample import best_of, closeness  # noqa: E402


def test_closeness_counts_every_kind_of_mistake():
    assert closeness("Işıklı Köşk", "IŞIKLI KÖŞK") == 1
    assert closeness("Işıklı Köşk", "Işkli Köşk") == pytest.approx(9 / 11)
    assert closeness("Kedi", "Kedi Kedi") < 0.5 and closeness("Kedi", "") == 0  # fazladan yazı da yanlıştır


def test_wrong_drafts_are_dropped_and_work_is_bounded():
    log = []
    drafts = {0: "Işkli", 1: "Işıkl", 2: "Işık"}

    def sketch(k):
        log.append(f"yarı{k}")
        return drafts.get(k, "Işkli"), k

    def finish(k):
        log.append(f"tam{k}")
        return drafts.get(k, "Işkli")

    assert best_of("Işık", sketch, finish, lambda im: ["x", im], 4) == ("Işık", 3, 1.0)  # okuyuculardan biri yeter
    assert log == ["yarı0", "yarı1", "yarı2", "tam2"]
    log.clear()
    im, k, c = best_of("Işık", sketch, finish, lambda im: [im], 1)  # tek hak: yarım + tamamlama
    assert (im, k) == ("Işkli", 1) and c < 1 and log == ["yarı0", "tam0"]
    log.clear()
    drafts.pop(2)
    im, k, _ = best_of("Işık", sketch, finish, lambda im: [im], 3)
    assert (im, k) == ("Işıkl", 2) and log == ["yarı0", "yarı1", "yarı2", "yarı3", "yarı4", "tam1"]  # en yakını tamamlanır, toplam 3 tam çizim


def test_final_is_read_again():
    """Ön izleme doğru, son hâli yanlışsa aramaya devam eder."""
    im, k, c = best_of("Aç", lambda k: ("Aç", k), lambda k: ["Ac", "Aç"][k], lambda im: [im], 3)
    assert (im, k, c) == ("Aç", 2, 1.0)


def test_generate_wires_helper_reader_and_seeds(tmp_path, monkeypatch):
    """Sahte çizici ve okuyucuyla: tarif çizime, kullanıcının yazdığı yazı denetime gider; tohum her denemede değişir."""
    import sys
    import types

    from PIL import Image

    from ebruli import sample
    from ebruli.config import Config

    calls = []

    class Painter:
        def __init__(self, m, loras, prompts, avoid=""):
            calls.append((loras, len(prompts)))

        def latents(self, p, seed, w, h, steps, guidance, peek=None, state=None, careful=False):
            if state:
                calls.append(("sürdü", state))
                return state[1]
            calls.append((p, seed))
            for i in range(steps):
                if peek and peek(i, seed, seed):
                    return None
            return seed

        def image(self, z):
            return Image.new("RGB", (8, 8), (z, 0, 0))

    def read(m, enc, dtype, ims):
        return ["Aç" if ims[0].getpixel((0, 0))[0] == 44 else "Ac"]

    fake = types.SimpleNamespace(Encoder=lambda: None, load=lambda lora: (lora, None), read=read)
    monkeypatch.setitem(sys.modules, "ebruli.reader.train", fake)
    monkeypatch.setattr("ebruli.reader.train", fake, raising=False)
    monkeypatch.setattr("ebruli.draw.Painter", Painter)
    monkeypatch.setattr(sample, "expand_all", lambda ps, lora: [f"EN {p}" for p in ps])
    out = sample.generate(Config(), "l+m", ['"Aç" yazan tabela', "kedi"], str(tmp_path), tries=5, readers=["o1", "o2"], helper="h")
    full = 'EN "Aç" yazan tabela. Yazının harfleri: A ç.'
    assert calls == [(["l", "m"], 2), (full, 42), (full, 43), (full, 44), ("sürdü", (15, 44)), ("EN kedi", 42)]
    assert out[0].with_suffix(".txt").read_text(encoding="utf-8") == f'"Aç" yazan tabela\n{full}\nyazı: doğru, 3. deneme\n'
    assert out[1].with_suffix(".txt").read_text(encoding="utf-8") == "kedi\nEN kedi\n"


def test_language_part_must_keep_quoted_text():
    from ebruli.dil import ascii_tr, guvenli

    p = 'Üzerinde "Işıklı Köşk" yazan tabela'
    assert guvenli(p, 'A sign that says "Işıklı Köşk"') == 'A sign that says "Işıklı Köşk"'
    assert guvenli(p, 'A sign that says "Isikli Kosk"') == p and guvenli(p, "") == p
    assert guvenli("çilek", "Strawberry.") == "Strawberry. çilek" and ascii_tr("ığüşöçİ") == "igusocI"


def test_retry_needs_a_reader(capsys):
    with pytest.raises(SystemExit):
        main(["-c", "configs/lora_768.yaml", "sample", "--dene", "3"])
    assert "--okuyucu gerekli" in capsys.readouterr().err


def test_files_say_they_are_ai_generated(tmp_path):
    from PIL import Image

    from ebruli.isaret import kaydet

    im = Image.effect_noise((32, 32), 40).convert("RGB")
    kaydet(im, tmp_path / "a.png")
    got = Image.open(tmp_path / "a.png")
    assert got.tobytes() == im.tobytes() and got.text["Comment"].startswith("Yapay zekâ ile üretildi: Ebruli")
    assert "trainedAlgorithmicMedia" in got.text["XML:com.adobe.xmp"]


def test_people_are_drawn_carefully():
    from ebruli.kisi import kisi_var

    assert all(map(kisi_var, ("Şemsiyeli bir kız", "A young woman reading", "Köy düğününde gelin")))
    assert not any(map(kisi_var, ("Kırmızı otomobil", "Kızılcık şerbeti", "A red classic car")))
