import io
import json

from PIL import Image

from ebruli.data.text_render import PHRASES, WORDS
from ebruli.eval_text import KALIP, YAZILAR, align, fold, judge, prompts, read_all, score, table


def test_fold_knows_turkish_case():
    assert fold("KADIKÖY") == fold("Kadıköy") != fold("KADİKÖY")
    assert fold("“Işıl Ağaç!”") == "ışıl ağaç" and fold("İstanbul’u") == "istanbul'u"


def test_align_and_score_count_letters():
    assert align("ışık", "işık") == [("ı", "i"), ("ş", "ş"), ("ı", "ı"), ("k", "k")]
    assert ("ı", "") in align("ışıklı", "ışkli") and align("", "ab") == [("", "a"), ("", "b")]
    s = score([{"yazi": "Işık", "okunan": "IŞIK"}, {"yazi": "Işık", "okunan": "Işik"}, {"yazi": "Çığ", "okunan": ""}])
    assert abs(s["tam"] - 1 / 3) < 1e-9 and s["karışan"] == [("ı→i", 1)]
    assert s["özel"]["ı"] == 3 / 5 and s["özel"]["ğ"] == 0 and "ö" not in s["özel"]


def test_our_texts_are_not_in_the_flat_training_lists():
    seen = {fold(x) for x in [*PHRASES, *WORDS]}
    assert not seen & {fold(t) for t in YAZILAR} and len(set(YAZILAR)) == 30
    assert all("{}" in k for k in KALIP)


def test_reading_and_table(tmp_path):
    rows = [{"id": f"00{i}", "bolum": b, "yazi": t} for i, (b, t) in enumerate((("kendi", "Hıçkırık"), ("dotting", "kız"), ("kendi", "yok")))]
    (tmp_path / "istemler.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    for r in rows[:2]:
        Image.new("RGB", (64, 64)).save(tmp_path / f"{r['id']}.webp")
    got = read_all(tmp_path, lambda p: {"000": "Hıçkırık", "001": "kiz"}[p.stem], workers=2)
    assert [r["okunan"] for r in got] == ["Hıçkırık", "kiz"]
    t = table([tmp_path])
    assert "| kendi | 1 | %100 | %100.0 |" in t and "ı→i (1)" in t


def test_judge_compares_with_human_labels(tmp_path):
    rows = [{"image": f"{i}.webp", "human_label": h, "target_text": "ışık"} for i, h in enumerate(("correct", "dotted", "correct"))]
    (tmp_path / "human_labeled.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    for r in rows:
        Image.new("RGB", (8, 8)).save(tmp_path / r["image"])
    j = judge(tmp_path, lambda p: {"0": "IŞIK", "1": "işik", "2": "isik"}[p.stem], workers=1)
    assert j["görsel"] == 3 and abs(j["uyum"] - 2 / 3) < 1e-9


def test_prompt_list_skips_empty_and_repeated_prompts(monkeypatch):
    rows = [{"prompt_text": t, "target_text": "ışık", "seed": s} for t, s in [("a", 1), (None, 1), ("a", 1), ("a", 2)]]
    body = "\n".join(map(json.dumps, rows)).encode()
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(body))
    got = prompts()
    assert [(r["istem"], r["tohum"]) for r in got if r["bolum"] == "dotting"] == [("a", 1), ("a", 2)]
    assert sum(r["bolum"] == "kendi" for r in got) == len(YAZILAR) * len(KALIP)
