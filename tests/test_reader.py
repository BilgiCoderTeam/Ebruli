import random

from ebruli.eval_text import fold
from ebruli.reader.data import TWIN, corrupt, pseudo, sample, text


def test_twins_are_symmetric():
    assert all(TWIN[TWIN[c]] == c for c in TWIN) and TWIN["ı"] == "i" and TWIN["İ"] == "I"


def test_corruption_changes_the_text_but_only_a_little():
    rng = random.Random(0)
    out = [corrupt("Işıklı Şehir", rng) for _ in range(300)]
    assert sum(o != "Işıklı Şehir" for o in out) > 290
    assert all(abs(len(o) - 12) <= 3 for o in out)
    assert any("i" in o.split()[0] for o in out)  # ı → i karışması veride bol olmalı


def test_samples_carry_their_text():
    rng = random.Random(1)
    for _ in range(12):
        im, t = sample(rng, [])
        assert im.mode == "RGB" and min(im.size) >= 576 and t.strip() and len(t) < 90
    assert len({fold(text(rng)) for _ in range(200)}) > 150 and all(pseudo(rng) for _ in range(50))
