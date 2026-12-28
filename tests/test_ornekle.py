import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("ornekle", Path(__file__).parents[1] / "scripts" / "ornekle.py")
ornekle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ornekle)


def test_stops_when_both_kinds_are_found():
    good, bad, unsure = [1, 1], [0.9, 0.8], [1, 0.9]
    assert not ornekle.enough([]) and not ornekle.enough([good]) and not ornekle.enough([bad, bad, unsure])
    assert ornekle.enough([bad, unsure, good]) and ornekle.enough([good] * 3) and ornekle.enough([bad] * 5)
    assert not ornekle.enough([good, good, unsure])


def test_prompts_carry_the_hint_and_avoid_the_exam(tmp_path):
    from ebruli.data.turkce import SINAV, lower

    ornekle.istem(tmp_path, 64, 3)
    rows = ornekle.read(tmp_path)
    assert len({r["yazi"] for r in rows}) == 64 and {r["dil"] for r in rows} == {"tr", "en"} and {r["kalip"] for r in rows} == set(range(16))
    assert all(f'"{r["yazi"]}"' in r["istem"] and (": " + " ".join(r["yazi"].split()[0])) in r["istem"] and lower(r["yazi"]) not in SINAV for r in rows)
