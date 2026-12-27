import random

import pytest
from PIL import Image, ImageDraw

from ebruli.config import Config
from ebruli.data import collect as col
from ebruli.data import text_render
from ebruli.data.buckets import buckets, fit, nearest
from ebruli.data.manifest import Deduper, Record, append, dhash, read, select, split_of
from ebruli.data.sources import OPEN_LICENSE, SOURCES, Raw


def photo(seed: int, size=(900, 700)) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", size, "gray")
    d = ImageDraw.Draw(img)
    for _ in range(40):
        x, y = rng.randrange(size[0]), rng.randrange(size[1])
        d.ellipse((x, y, x + rng.randrange(40, 300), y + rng.randrange(40, 300)), fill=tuple(rng.randrange(256) for _ in range(3)))
    return img


def test_split_is_stable_and_small():
    s = [split_of(f"a:{i}") for i in range(5000)]
    assert s == [split_of(f"a:{i}") for i in range(5000)]
    assert 0.01 < s.count("val") / 5000 < 0.03


def test_group_keeps_same_sentence_on_one_side():
    rs = [Record(f"t:{i}", "text_tr", "", 1, 1, ["x"], group="text:ışık") for i in range(50)]
    assert len({r.split for r in rs}) == 1


def test_dedup_catches_resized_copy_not_other_images():
    d, a = Deduper(), photo(1)
    assert not d.seen(dhash(a))
    assert d.seen(dhash(a.resize((450, 350))))
    assert not d.seen(dhash(photo(2)))


def test_dedup_finds_every_three_bit_neighbour():
    rng = random.Random(0)
    for _ in range(300):
        d, v = Deduper(), rng.getrandbits(64)
        d.seen(f"{v:016x}")
        for b in rng.sample(range(64), 3):
            v ^= 1 << b
        assert d.seen(f"{v:016x}")


@pytest.mark.parametrize("res", [512, 768, 1024])
def test_buckets(res):
    bs = buckets(res)
    assert (res, res) in bs
    for w, h in bs:
        assert w % 32 == 0 and h % 32 == 0
        assert abs(w * h / res**2 - 1) < 0.08
    assert nearest(1000, 1000, bs) == (res, res)
    assert fit(photo(3), nearest(900, 700, bs)).size == nearest(900, 700, bs)


def test_captions():
    assert col.clean_caption("Resimde uzun bir masa var.") == "Uzun bir masa var."
    assert col.clean_caption("Resimde iki kedi var.") == "İki kedi var."
    assert col.clean_caption("Görüntü, mavi bir botu gösteriyor.") == "Görüntü, mavi bir botu gösteriyor."
    # tırnak: yazı tarifinin başındaki ya da sonundaki tırnak silinmez (27 Aralık 2026'ya kadar siliniyordu)
    for t in ('"Hoş geldiniz" yazan ahşap tabela', 'Ahşap tabela: "Hoş geldiniz"', '"Aç" ve "Kapa"'):
        assert col.clean_caption(t) == t
    assert col.clean_caption('"Kırmızı bir araba"') == "Kırmızı bir araba"
    assert col.clean_caption('Kırmızı bir araba"') == "Kırmızı bir araba"
    assert col.caption_ok("Kırmızı bir araba")
    assert not col.caption_ok("The image shows a red car")
    assert not col.caption_ok("masa masa masa masa masa masa için")


def test_open_license():
    for x in ("CC BY-SA 4.0", "CC0", "Public domain", "CC BY 2.0"):
        assert OPEN_LICENSE.match(x)
    for x in ("CC BY-NC 4.0", "CC BY-NC-ND 2.0", "Fair use", ""):
        assert not OPEN_LICENSE.match(x)


def test_collect_filters_and_resumes(tmp_path, monkeypatch):
    def fake(seed=0):
        yield Raw("1", ["Renkli daireler ve gri bir arka plan"], image=photo(1))
        yield Raw("kopya", ["Aynı görselin küçüğü ve kopyası"], image=photo(1).resize((800, 622)))
        yield Raw("kucuk", ["Çok küçük bir görsel"], image=photo(4, (200, 200)))
        yield Raw("en", ["an english caption"], image=photo(5))
        yield Raw("2/../x", ["Başka daireler ve bir zemin"], image=photo(6))

    monkeypatch.setitem(SOURCES, "fake", fake)
    m = tmp_path / "m.jsonl"
    s = col.collect("fake", 10, str(tmp_path), str(m), workers=2, min_free_gb=0)
    assert (s["eklendi"], s["atıldı_kopya"], s["atıldı_küçük"], s["atıldı_açıklama"]) == (2, 1, 1, 1)
    rows = list(read(m))
    assert all((tmp_path / r.image).resolve().is_relative_to(tmp_path / "images") and (tmp_path / r.image).exists() for r in rows)
    again = col.collect("fake", 10, str(tmp_path), str(m), workers=2, min_free_gb=0)
    assert again["eklendi"] == 0 and len(list(read(m))) == 2


@pytest.mark.skipif(not text_render.fonts(), reason="Türkçe yazı tipi yok")
def test_text_samples():
    it = text_render.samples(0)
    for _ in range(40):
        r = next(it)
        assert r.group.startswith("text:") and len(set(r.tr)) == 2
        assert r.image.convert("L").getextrema()[0] != r.image.convert("L").getextrema()[1]
        assert r.tr[0].split('"')[1] == r.tr[1].split('"')[1]


def test_append_roundtrip(tmp_path):
    r = Record("a:1", "a", "x.jpg", 10, 20, ["ışık"], ["light"])
    append(tmp_path / "m.jsonl", [r])
    assert list(read(tmp_path / "m.jsonl")) == [r]


def test_select_limits_weights_and_licence(tmp_path):
    data = Config().data
    data.manifest = str(tmp_path / "m.jsonl")
    rs = [Record(f"{s}:{i}", s, "x.jpg", 1, 1, ["a"], commercial=s != "arastirma") for s in ("bol", "az", "kapali", "arastirma") for i in range(200)]
    append(data.manifest, rs)
    data.weights, data.limits = {"bol": 0.5, "az": 0.5, "kapali": 0.0, "arastirma": 1.0}, {"bol": 50}
    a = select(data)
    assert {s: sum(r.source == s for r in a) for s in ("bol", "az", "kapali", "arastirma")} == {"bol": 50, "az": 200, "kapali": 0, "arastirma": 200}
    append(data.manifest, [Record(f"bol:{i}", "bol", "x.jpg", 1, 1, ["a"], commercial=True) for i in range(200, 260)])
    data.limits, data.commercial_only = {"bol": 100}, True
    b = [r.id for r in select(data) if r.source == "bol"]
    assert len(b) == 100 and all(r.source != "arastirma" for r in select(data))
    assert len({r.id for r in a if r.source == "bol"} & set(b)) > 35  # sınır büyüyünce eskilerin çoğu kalır: latent yeniden yazılmaz


def test_merge_skips_known_missing_and_duplicate(tmp_path):
    root, extra = tmp_path / "data", tmp_path / "ek"
    def make(base, rid, src, seed, save=True):
        im = Image.linear_gradient("L").rotate(seed)
        p = base / "images" / src / f"{rid}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        if save:
            im.convert("RGB").save(p)
        return Record(f"{src}:{rid}", src, f"images/{src}/{rid}.jpg", 64, 64, ["a"], phash=dhash(im.convert("RGB")))

    append(root / "manifest.jsonl", [make(root, "1", "commons", 0)])
    append(extra / "manifest.jsonl", [make(extra, "1", "commons", 0), make(extra, "2", "commons_ara", 0), make(extra, "3", "commons_ara", 270),
                                      make(extra, "4", "commons_ara", 45, save=False)])
    s = col.merge(str(extra), str(root), str(root / "manifest.jsonl"))
    assert (s["var"], s["kopya"], s["görsel_yok"], s["eklendi"]) == (1, 1, 1, 1)
    assert [r.id for r in read(root / "manifest.jsonl")] == ["commons:1", "commons_ara:3"] and (root / "images/commons_ara/3.jpg").exists()
    assert col.merge(str(extra), str(root), str(root / "manifest.jsonl"))["eklendi"] == 0
