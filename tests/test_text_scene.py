import random

from PIL import Image

from ebruli.data.text_render import fonts, small_caps
from ebruli.data.text_scene import RENK, SAHNELER, captions, contrast, lum, poster, split_lines, stamp, wrap_for
from ebruli.data.turkce import TURLER


def test_lines_keep_every_word_and_balance():
    t = "Bakarsan bağ, bakmazsan dağ olur"
    for n in range(1, 6):
        ls = split_lines(t, n)
        assert " ".join(ls) == t and len(ls) == n
    assert split_lines("Çıkış", 3) == ["Çıkış"]
    assert len(wrap_for(t, 6)) < len(wrap_for(t, 0.8))


def test_stamp_box_matches_the_ink():
    font = next(f for f in fonts() if "DejaVuSans" in f)
    mask, (x0, y0, x1, y1) = stamp("Işık", font, (800, 400))
    a = mask.getbbox()
    assert abs(a[0] / 800 - x0) < 0.05 and abs(a[2] / 800 - x1) < 0.03
    assert abs(1 - a[3] / 400 - y0) < 0.03 and abs(1 - a[1] / 400 - y1) < 0.03
    im, name = poster(random.Random(0), mask, "beyaz", "siyah")
    assert im.size == mask.size and name.startswith("beyaz") and isinstance(im, Image.Image)


def test_captions_carry_the_exact_text():
    rng = random.Random(0)
    s = {"ad": "ahşap tabela", "ne": "ahşap bir tabela", "yer": "taş duvarda asılı", "harf": "beyaz oyma harflerle", "isik": "gün ışığı"}
    s["aci"] = "yandan görünüm"
    for t in ("Işıklar Kahvesi", "Ayşegül Teyze'nin Mutfağı"):
        for d in (s, {k: v for k, v in s.items() if k != "ne"}):
            c = captions(rng, t, d)
            assert len(c) == 3 and all(f'"{t}"' in x for x in c) and c[0].startswith("Taş duvarda")


def test_colors_and_kinds():
    rng = random.Random(0)
    assert all(abs(lum(RENK[contrast(rng, b / 10)]) - b / 10) > 0.35 for b in range(11))
    assert all(k in TURLER for _, ks, _ in SAHNELER.values() for k in ks)
    assert not small_caps(next(f for f in fonts() if "DejaVuSans" in f))


def test_rendered_scenes_become_records(tmp_path, monkeypatch):
    import json

    from ebruli.data import sources
    from ebruli.data.collect import collect
    from ebruli.data.manifest import read

    d = tmp_path / "sahne"
    d.mkdir()
    rows = [{"id": f"1-{i}", "tr": [f'"{t}" yazan ahşap tabela'], "yazi": t} for i, t in enumerate(("Işık", "IŞIK", "Çıkış"))]
    for r in rows[:2]:
        Image.new("RGB", (1024, 768), "white").save(d / f"{r['id']}.webp")
    (d / "kayit-0-1.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    monkeypatch.setitem(sources.SOURCES, "yazi_sahne", lambda seed=0: sources.yazi_sahne(seed, str(d)))
    collect("yazi_sahne", 10, str(tmp_path), str(tmp_path / "m.jsonl"), min_free_gb=0)
    got = list(read(tmp_path / "m.jsonl"))
    assert [r.id for r in got] == ["yazi_sahne:1-0", "yazi_sahne:1-1"]  # görseli gelmemiş kayıt atlanır, aynı görünenler kalır
    assert got[0].split == got[1].split and got[0].group == got[1].group  # aynı yazı iki tarafa düşmez
