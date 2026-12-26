
from PIL import Image

from ebruli.data.caption import build, data_url, load, parse, topic
from ebruli.data.manifest import Record

LONG = 'Bakır bir cezve, uzun ahşap saplı, üzerinde köpük. Yanında "Kurukahveci" yazan kâğıt torba, yumuşak yan ışık.'
GOOD = f"{LONG} Bu görüntü sıcak bir his veriyor.\n\nköpüklü bakır cezve."


def record(tmp_path, i=1):
    Image.new("RGB", (1500, 900), "brown").save(tmp_path / f"{i}.jpg")
    return Record(f"commons:{i}", "commons", f"{i}.jpg", 1500, 900, ["Türk kahvesi fotoğrafı", "Türkiye'den Türk kahvesi"])


def test_parse_keeps_text_and_drops_only_the_bad_sentence():
    tr, why = parse(GOOD)
    assert why == "" and tr == [LONG, "köpüklü bakır cezve"]
    assert parse("bilmiyorum")[1] == "satır" and parse("kısa\nev")[1] == "uzun_boy"
    assert parse(GOOD.replace("köpük.", "köpük 있으며."))[1] == "yabancı_harf"
    assert parse(f"1. satır: {LONG}\nİSTEM:\n\"cezve\"", "cezve")[0] == [LONG, "cezve"]  # konu adı görseldeki yazı sanılmasın
    columns = "Antik taş sütunlar, kemerler ve heykellerle çevrili geniş bir meydan."
    assert parse(f"{columns}\nCelsus Kütüphanesi meydanı", "Celsus Kütüphanesi")[0][0] == f"Celsus Kütüphanesi. {columns}"
    assert parse(f"{columns}\nantik sütunlar", "Celsus Kütüphanesi")[0][0] == columns  # model görmediyse ad eklenmez


def test_topic_comes_from_the_category(tmp_path):
    assert topic(record(tmp_path)) == "Türk kahvesi"
    assert data_url(tmp_path / "1.jpg").startswith("data:image/jpeg;base64,")


def test_build_resumes_and_load_skips_rejects(tmp_path):
    rows, calls = [record(tmp_path, i) for i in (1, 2)], []

    def ask(path, konu, temperature):
        calls.append(path.name)
        assert konu == "Türk kahvesi"
        return GOOD if path.name == "1.jpg" else "??"

    out = tmp_path / "c.jsonl"
    s = build(rows, tmp_path, out, ask, workers=2)
    assert (s["eklendi"], s["atıldı_satır"]) == (1, 1) and sorted(calls) == ["1.jpg", "2.jpg", "2.jpg"]
    assert list(load(out)) == ["commons:1"] and load(out)["commons:1"][0] == LONG
    build(rows, tmp_path, out, ask)
    assert len(calls) == 3 and load(tmp_path / "yok.jsonl") == {}
