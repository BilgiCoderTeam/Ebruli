import json

import pytest

from ebruli.data.manifest import Record, append
from ebruli.prompt.pairs import SHOTS, build, check, drop_mood, from_captions, grounded, parse, quoted, quotes, second_round, tidy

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


def test_expand_writes_english_and_falls_back_to_the_users_words():
    from ebruli.prompt.expand import accept, expand, is_english

    sign = 'A wooden shop sign with "Hoş geldiniz" written on it in white letters, warm light.'
    assert accept('"Hoş geldiniz" yazan tabela', sign)
    assert not accept('"Hoş geldiniz" yazan tabela', sign.replace("Hoş", "Hos"))  # tek harf bile değişmemeli
    assert not accept('"Hoş geldiniz" yazan tabela', sign.replace('"Hoş geldiniz"', "Welcome"))  # yazı çevrilmemeli
    assert not accept("van kedisi", "Bembeyaz uzun tüylü bir kedi, bir gözü mavi bir gözü kehribar rengi, halının üzerinde.")
    assert is_english("A plate of İznik pottery on a table in Ortaköy") and not is_english("van kedisi")
    seen = []
    assert expand("ebru  lale", lambda s, k: seen.append((s, k)) or "") == "ebru lale" and seen == [("ebru lale", k) for k in range(3)]
    cat = "A Turkish Van cat with long white fur, one blue eye and one amber eye, sitting on a carpet."
    assert expand("van kedisi", lambda s, k: cat if k else "") == cat
    assert expand(cat, lambda s, k: 1 / 0) == cat  # İngilizce istem olduğu gibi gider


def test_tiny_model_learns_only_the_long_part_and_resumes(tmp_path):
    """Gerçek döngü, minik rastgele Qwen3 ile CPU'da: kayıp düşmeli, kesilip sürdürülünce aynı yere varmalı."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from ebruli.prompt.train import Fitter, PromptCfg, encode, lora_config, read_pairs

    rows = quoted(80)
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [*rows, {**rows[0], "id": "x", "red": "kalıp"}]), encoding="utf-8")
    train, val = read_pairs(p)
    assert len(train) + len(val) == 80
    val = val or [train.pop()]
    chars = sorted({ch for r in rows for ch in r["kisa"] + r["uzun"]} | set("Kısa: \nAyrıntılı:"))
    vocab = {"<bos>": 0, "<eos>": 1, "<unk>": 2, **{ch: i + 3 for i, ch in enumerate(chars)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<bos>", eos_token="<eos>", unk_token="<unk>")
    ids, labels = encode(tok, "ab", "cd")
    assert ids[-1] == 1 and labels.count(-100) == len(ids) - 4 and ids[labels.count(-100) :] == labels[labels.count(-100) :]

    def fitter(out):
        torch.manual_seed(0)
        size = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16}
        base = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(vocab), **size))
        base.lm_head.weight.data *= 30  # donuk ve rastgele çıkış katmanı küçükken kayıp log(sözlük)'ten aşağı inemez
        c = PromptCfg(rank=8, dropout=0.0, lr=1e-2, batch=2, accum=2, epochs=2, eval_every=5, patience=99)
        return Fitter(get_peft_model(base, lora_config(c, LoraConfig)), tok, train, val, c, out, device="cpu")

    a = fitter(tmp_path / "a")
    first = a.validate()
    a.run()
    assert a.best < first * 0.9 and (tmp_path / "a" / "best" / "adapter_config.json").exists()

    cut = fitter(tmp_path / "b")
    for _ in range(10):
        cut._update()
    cut._save()  # burada elektrik kesildi
    rest = fitter(tmp_path / "b")
    rest.run()
    assert rest.step == a.step and abs(rest.validate() - a.validate()) < 1e-3


def test_mood_filler_is_dropped_but_objects_stay():
    assert drop_mood("Taş köprü, yeşil nehir, huzurlu ve kartpostallık bir manzara.") == "Taş köprü, yeşil nehir."
    assert drop_mood("Ahşap masa. Sıcak ve davetkar atmosfer. beyaz fincan, buhar.") == "Ahşap masa. Beyaz fincan, buhar."
    long = "Göreme'nin eşsiz peribacaları üzerinde süzülen (kırmızı, sarı) çizgili on iki sıcak hava balonu."
    assert drop_mood(long) == long  # somut şey anlatan uzun parça, içinde "eşsiz" geçse de kalır


def test_second_round_mixes_clean_pairs_and_culture(tmp_path):
    long = "Bakır bir cezve, uzun ahşap saplı, içinde köpüklü kahve, davetkar atmosfer. Arka planda koyu ahşap duvar."
    caps = [{"id": f"commons:{i}", "tr": [long, "köpüklü bakır cezve"]} for i in range(3)] + [{"id": "commons:9", "tr": []}]
    c = tmp_path / "c.jsonl"
    c.write_text("\n".join(map(json.dumps, caps)), encoding="utf-8")
    got = {r["id"]: r for r in from_captions(c, {"commons:0": "cezve", "commons:1": "simit", "commons:2": "cezve"}, per_topic=1)}
    # görselde olmayan "simit" öğretilmez; konu başına sınır aşılmaz
    assert set(got) == {"melez-k:commons:0", "melez-t:commons:0", "melez-k:commons:1", "melez-k:commons:2"}
    assert got["melez-t:commons:0"]["kisa"] == "cezve" and "atmosfer" not in got["melez-t:commons:0"]["uzun"]

    m = tmp_path / "m.jsonl"
    append(m, [Record("commons:0", "commons", "x.jpg", 1, 1, ["cezve fotoğrafı"])])
    base = {"kaynak": "itu_long", "split": "train"}
    first = [{**base, "id": "itu_long:1", "kisa": "taş köprü", "uzun": "Taş bir köprü, altında yeşil nehir, kıyıda söğütler, huzurlu atmosfer."},
             {**base, "id": "itu_long:2", "kisa": "x", "uzun": "y", "red": "json"}]
    f = tmp_path / "f.jsonl"
    f.write_text("\n".join(map(json.dumps, first)), encoding="utf-8")
    n = second_round(f, c, m, tmp_path / "o.jsonl")
    rows = [json.loads(x) for x in (tmp_path / "o.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(n.values()) == len(rows) == 5 and rows[0]["uzun"] == "Taş bir köprü, altında yeşil nehir, kıyıda söğütler."
