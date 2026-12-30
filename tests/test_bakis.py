import json
import random

import pytest
from PIL import Image

from ebruli.bakis import SINAV, YERLER, Yerler, uzaklik
from ebruli.data.manifest import Record


def test_yerler(tmp_path):
    (tmp_path / "images").mkdir()
    m, p = [], []
    for ad in ("Galata Kulesi", SINAV[0], "lahmacun"):
        for i in range(10):
            yol = f"images/{ad[:3]}{i}.jpg"
            Image.new("RGB", (900, 700), (i * 20, 90, 90)).save(tmp_path / yol)
            r = Record(f"commons:{ad}{i}", "commons", yol, 900, 700, [f"{ad} fotoğrafı"], phash=f"{(1 << (6 * i + 6)) - 1:016x}"[-16:])
            m.append(json.dumps(vars(r), ensure_ascii=False))
            p.append(json.dumps({"id": r.id, "begeni": 5.0}, ensure_ascii=False))
    (tmp_path / "manifest.jsonl").write_text("\n".join(m), encoding="utf-8")
    (tmp_path / "puan.jsonl").write_text("\n".join(p), encoding="utf-8")
    y = Yerler(tmp_path)
    assert y.ad == ["Galata Kulesi"]  # sınav yeri ve yemek girmez
    for s in range(20):
        c = y.cift(random.Random(s), 64)
        assert c["once"].size == c["sonra"].size == (64, 64) and "Galata Kulesi" in c["komut"]
    assert not set(SINAV) & set(YERLER)


@pytest.mark.parametrize(("a", "b", "n"), [("0f", "00", 4), ("", "", 0)])
def test_uzaklik(a, b, n):
    assert uzaklik(a, b) == n
