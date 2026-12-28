import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from ebruli.data import harf  # noqa: E402
from ebruli.data.buckets import buckets  # noqa: E402
from ebruli.data.turkce import SINAV, lower  # noqa: E402
from ebruli.flow import pull, text_error  # noqa: E402


def test_edit_changes_exactly_a_little():
    rng = random.Random(0)
    for _ in range(300):
        t = harf.words(rng)
        e = harf.edit(t, rng)
        assert e != t and abs(len(e) - len(t)) <= 1 and '"' not in e and lower(t) not in SINAV


def test_pair_describes_the_picture_and_its_near_miss():
    rng, seen = random.Random(1), set()
    for k in range(6):
        p = harf.pair(rng, [], sizes=buckets(768) if k % 2 else harf.SIZES)
        assert p["caption"] != p["neg"] and p["caption"].count('"') == p["neg"].count('"') == 2
        _, h, w = p["z"].shape
        assert (w, h) in buckets(768 if k % 2 else 1024) and p["mask"].shape == (h // 8, w // 8) and 0.002 < p["mask"].mean() < 0.6
        assert -1 <= p["z"].min() and p["z"].max() <= 1 and 0 < p["diff"].sum() and p["diff"].shape == p["mask"].shape
        seen.add(p["caption"])
    assert len(seen) == 6


def test_diff_is_mostly_just_the_dot():
    """ı → i: ayrılan yer yazının küçük bir parçası. (El yazısı gibi birkaç yazı tipinde i daha geniş, gerisi de kayar.)"""
    rng, share = random.Random(4), []
    for _ in range(9):
        p = harf.picture("Kılıç", "Kiliç", rng, [])
        share.append((p["diff"].sum() / p["mask"].sum()).item())
    assert min(share) > 0 and sorted(share)[4] < 0.2


def test_pull_is_strong_only_while_the_two_are_confused():
    p = pull(torch.tensor([-0.05, 0.0, 0.05]), 0.01)
    assert p[0] > 0.99 and p[1] == 0.5 and p[2] < 0.01


def test_text_error_looks_only_at_the_letters():
    goal, m = torch.zeros(1, 16, 8, 8), torch.zeros(1, 8, 8)
    m[0, 2:4, 2:4], m[0, 5, 5] = 1, 0.25
    v = torch.ones(1, 16, 8, 8)
    assert text_error(v, goal, m).item() == 1
    v[:, :, 2:4, 2:4] = 0
    assert text_error(v, goal, m).item() == 0
