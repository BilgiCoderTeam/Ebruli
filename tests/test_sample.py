import pytest

pytest.importorskip("torch")

from ebruli.cli import main  # noqa: E402
from ebruli.sample import best_of, closeness  # noqa: E402


def test_closeness_counts_every_kind_of_mistake():
    assert closeness("Işıklı Köşk", "IŞIKLI KÖŞK") == 1
    assert closeness("Işıklı Köşk", "Işkli Köşk") == pytest.approx(9 / 11)
    assert closeness("Kedi", "Kedi Kedi") < 0.5 and closeness("Kedi", "") == 0  # fazladan yazı da yanlıştır


def test_draws_until_the_text_is_right():
    seen, texts = [], {"a": ["Işkli Köşk", "Isikli"], "b": ["Işıkli Köşk", "x"], "c": ["y", "Işıklı Köşk"], "d": ["Işıklı Köşk"]}

    def draw(k):
        seen.append(k)
        return "abcd"[k]

    assert best_of("Işıklı Köşk", draw, texts.get, 4) == ("c", 3, 1.0) and seen == [0, 1, 2]  # okuyuculardan biri yeter; doğrusu bulununca durur
    im, k, c = best_of("Işıklı Köşk", draw, texts.get, 2)
    assert (im, k) == ("b", 2) and 0.9 < c < 1  # doğrusu yoksa en yakını


def test_generate_wires_helper_reader_and_seeds(tmp_path, monkeypatch):
    """Sahte çizici ve okuyucuyla: tarif çizime, kullanıcının yazdığı yazı denetime gider; tohum her denemede değişir."""
    import sys
    import types

    from PIL import Image

    from ebruli import sample
    from ebruli.config import Config

    calls = []

    class Pipe:
        def to(self, _):
            return self

        def load_lora_weights(self, lora):
            calls.append(lora)

        def __call__(self, prompt, generator, **_):
            calls.append((prompt, generator))
            return types.SimpleNamespace(images=[Image.new("RGB", (8, 8), (generator, 0, 0))])

    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(ZImagePipeline=types.SimpleNamespace(from_pretrained=lambda *a, **k: Pipe())))
    def read(m, enc, dtype, ims):
        return ["Aç" if ims[0].getpixel((0, 0))[0] == 44 else "Ac"]

    fake = types.SimpleNamespace(Encoder=lambda: None, load=lambda lora: (lora, None), read=read)
    monkeypatch.setitem(sys.modules, "ebruli.reader.train", fake)
    monkeypatch.setattr("ebruli.reader.train", fake, raising=False)
    monkeypatch.setattr(sample.torch, "Generator", lambda _: types.SimpleNamespace(manual_seed=lambda s: s))
    monkeypatch.setattr(sample, "expand_all", lambda ps, lora: [f"EN {p}" for p in ps])
    out = sample.generate(Config(), "l", ['"Aç" yazan tabela', "kedi"], str(tmp_path), tries=5, readers=["o1", "o2"], helper="h")
    assert calls == ["l", ('EN "Aç" yazan tabela', 42), ('EN "Aç" yazan tabela', 43), ('EN "Aç" yazan tabela', 44), ("EN kedi", 42)]
    assert out[0].with_suffix(".txt").read_text(encoding="utf-8") == '"Aç" yazan tabela\nEN "Aç" yazan tabela\nyazı: doğru, 3. deneme\n'
    assert out[1].with_suffix(".txt").read_text(encoding="utf-8") == "kedi\nEN kedi\n"


def test_retry_needs_a_reader(capsys):
    with pytest.raises(SystemExit):
        main(["-c", "configs/lora_768.yaml", "sample", "--dene", "3"])
    assert "--okuyucu gerekli" in capsys.readouterr().err
