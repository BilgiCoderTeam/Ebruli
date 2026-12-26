import random
from pathlib import Path

from ebruli.data.turkce import SINAV, TURLER, lower, phrase, upper


def test_case_rules_are_turkish():
    assert upper("ışık içinde") == "IŞIK İÇİNDE" and lower("IŞIK İÇİNDE") == "ışık içinde"
    assert lower(upper("Çığ düştü, kâğıt ıslandı")) == "çığ düştü, kâğıt ıslandı"


def test_phrases_are_many_and_never_from_the_exam():
    rng = random.Random(1)
    seen = {k: {phrase(k, rng) for _ in range(600)} for k in TURLER}
    assert sum(map(len, seen.values())) > 3000
    assert not {lower(t) for v in seen.values() for t in v} & SINAV
    text = "".join(t for v in seen.values() for t in v)
    assert all(text.count(ch) > 100 for ch in "ıİğşçöüIŞÇÖÜĞ")


def test_exam_list_covers_the_prompt_files():
    import re

    root = Path(__file__).parents[1]
    files = [root / "src/ebruli/sample.py", root / "configs/istem_50.txt"]
    for f in files:
        for t in re.findall(r'"([^"\n]+)"', f.read_text(encoding="utf-8")) if f.exists() and f.suffix == ".txt" else []:
            assert lower(t) in SINAV, t
