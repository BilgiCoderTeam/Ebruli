import json

from ebruli.prompt.pairs import SHOTS, build, check, grounded, parse, quoted, quotes, tidy

LONG = "Ahşap bir masanın üzerinde beyaz fincanda kahve, yanında bir kitap, yumuşak gün ışığı."


def test_quotes_ignore_apostrophes():
    assert quotes("Milano'daki Castello, Kuala Lumpur'da akşam") == []
    assert quotes("üzerinde \"Hoş geldiniz\" yazan, 'FRIAR' tabelalı") == ["FRIAR", "Hoş geldiniz"]
    assert quotes("“Günaydın” yazılı kupa") == ["Günaydın"]


def test_check_keeps_text_identical():
    assert check("kafede kahve ve kitap", LONG) == ""
    assert check("altın 'FRIAR' tabelası", LONG) == "yazı"  # yazı düşmüş
    assert check("kafede kahve", LONG + ' Fincanda "Kahve" yazısı.') == "yazı"  # istenmeyen yazı eklenmiş
    assert check("kafede bir masanın üzerinde duran beyaz fincanda sıcak kahve", LONG) == "kısa_uzun"
    assert check("kahve", "Görüntü, bir masanın üzerinde duran beyaz bir fincanı gösteriyor.") == "kalıp"
    assert check("süslü saray", "Altın süslemeli, gösterişli çatıları olan bir saray, önünde geniş bir avlu.") == ""


def test_tidy_drops_only_the_bad_sentence():
    short, long = tidy("sokak feneri", "Sokakta asılı kâğıt fenerler. Bu sahne huzur duygusu yaratıyor. Üzerinde 'FRIAR' yazıyor. Gece, ıslak zemin.")
    assert (short, long) == ("sokak feneri", "Sokakta asılı kâğıt fenerler. Gece, ıslak zemin.")
    assert tidy("Petronas İkiz Kuleleri, Kuala Lumpur, alçak açı, yüksek binalar", "x")[0] == "Petronas İkiz Kuleleri, Kuala Lumpur"
    assert tidy("tek parça çok uzun bir istem burada duruyor işte", "x")[0].endswith("işte")  # virgül yoksa kesilmez, elenir


def test_copy_of_the_example_is_caught():
    source = "Görüntü, Kuala Lumpur'daki Petronas İkiz Kuleleri'ni alçak açıdan gösteriyor; cam ve çelik cepheler güneşi yansıtıyor."
    assert grounded(SHOTS[1][2], source) < 0.3
    assert check("Petronas İkiz Kuleleri", SHOTS[1][2], source) == "uydurma"
    assert check("Petronas İkiz Kuleleri", "Petronas İkiz Kuleleri alçak açıdan, cam ve çelik cepheler güneşi yansıtıyor.", source) == ""


def test_parse():
    assert parse('Tabii: {"kisa":"kırmızı araba.","uzun":"Bir  araba"} ') == ("kırmızı araba", "Bir araba")
    assert parse("json yok") is None and parse('{"kisa":"x"}') is None


def test_build_retries_records_rejects_and_resumes(tmp_path):
    calls = []

    def ask(caption, temperature):
        calls.append((caption, temperature))
        if caption == "bozuk":
            return "??"
        if caption.startswith("ikinci") and temperature < 0.5:
            return json.dumps({"kisa": "k", "uzun": "Görüntü bir evi gösteriyor, önünde bir ağaç var ve hava güneşli."})
        return json.dumps({"kisa": "kafede kahve", "uzun": LONG})

    rows = [{"id": f"itu_long:{i}", "text": t} for i, t in enumerate((LONG + " İyi.", "ikinci " + LONG, "bozuk"))]
    out = tmp_path / "p.jsonl"
    s = build(rows, out, ask, workers=2)
    assert (s["eklendi"], s["atıldı_json"]) == (2, 1) and len(calls) == 5
    got = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in got] == [r["id"] for r in rows]
    assert got[2]["red"] == "json" and "red" not in got[0]
    assert build(rows, out, ask)["var"] == 3 and len(calls) == 5  # atılan da yeniden sorulmaz


def test_quoted_pairs_keep_text_and_split():
    rs = quoted(300)
    assert len({(r["kisa"], r["uzun"]) for r in rs}) == 300
    side = {}
    for r in rs:
        assert quotes(r["kisa"]) == quotes(r["uzun"]) and len(quotes(r["kisa"])) == 1
        assert check(r["kisa"].split('"')[0] + "x", LONG) in ("", "kısa_uzun")
        side.setdefault(quotes(r["kisa"])[0].lower(), set()).add(r["split"])
    assert all(len(v) == 1 for v in side.values())
