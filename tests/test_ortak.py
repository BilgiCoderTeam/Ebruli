"""Ortak eğitim: iş kaybolmaz, iki kez sayılmaz, bozuk katkı girmez, kart sonradan katılabilir."""

import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from ebruli.ortak import Hub, Peer, get_json, put_json  # noqa: E402


def peer(path, name, value=0.0, wait=0.0):
    p, s = [torch.full((3, 2), value), torch.full((4,), value)], [torch.full((3, 2), value - 0.5), torch.full((4,), value - 0.5)]
    return Peer(path / name, name, p, s, wait)


def carry(hub, p, now=None):
    """Kartın klasöründekini ortağa götürür, cevabı geri koyar (gerçekte bunu halley'deki betik yapar)."""
    from safetensors.numpy import load_file, save_file

    m = get_json(p.dir / "cikan.json")
    g = hub.merge(m, load_file(p.dir / "cikan.safetensors"), now)
    save_file(hub.w, p.dir / "gelen.safetensors")
    put_json(p.dir / "gelen.json", g)
    return g


def exchange(hub, p, now=None, join=False):
    p.wait = 5
    t = threading.Thread(target=p.join if join else p.sync)
    old = get_json(p.dir / "cikan.json")
    t.start()
    while (m := get_json(p.dir / "cikan.json")) is None or m == old:
        time.sleep(0.01)
    g = carry(hub, p, now)
    t.join()
    return g


def work(p, amount, n=10):
    with torch.no_grad():
        for x in (*p.params, *p.shadow):
            x += amount
    p.n += n


def at(p):
    return [round(float(x.mean()), 3) for x in p.params]  # fark fp16 ile taşınır


def test_one_card_alone_is_plain_training(tmp_path):
    hub, a = Hub(tmp_path / "h"), peer(tmp_path, "a", 1.0)
    exchange(hub, a, 0, join=True)
    for i in range(3):
        work(a, 0.1)
        g = exchange(hub, a, i + 1)
    assert at(a) == [1.3, 1.3] and a.position == 30 and g["pay"] == 1.0
    assert float(a.shadow[0].mean()) == pytest.approx(0.8, abs=1e-3)  # ortalama ağırlığın aradaki farkı korunur


def test_two_cards_share_and_a_late_card_gets_everything(tmp_path):
    hub, a, b = Hub(tmp_path / "h"), peer(tmp_path, "a", 1.0), peer(tmp_path, "b", 7.0)
    exchange(hub, a, 0, join=True)
    work(a, 0.1)
    exchange(hub, a, 10)
    g = exchange(hub, b, 20, join=True)  # sonradan katılan kendi ağırlığını değil ortağınkini alır
    assert at(b) == [1.1, 1.1] and b.position == 10 and g["not"] == "katıldı"
    work(a, 0.1)
    work(b, 0.2, n=5)
    share = 2**-0.4
    exchange(hub, a, 30)
    assert at(a) == [round(1.1 + share * 0.1, 3)] * 2
    exchange(hub, b, 40)
    assert at(b) == [round(1.1 + share * 0.3, 3)] * 2 and b.position == 25  # iki kartın öğrendiği de içinde
    work(b, 0.1, n=5)
    assert exchange(hub, b, 10_000)["pay"] == 1.0  # a kopmuş: b tek başınaymış gibi tam hızda


def test_lost_reply_is_not_counted_twice(tmp_path):
    hub, a = Hub(tmp_path / "h"), peer(tmp_path, "a", 1.0)
    exchange(hub, a, 0, join=True)
    work(a, 0.1)
    a.wait = 0.0
    assert "cevap gelmedi" in a.sync()["uyari"] and not (a.dir / "cikan.json").exists()
    assert a.position == 10 and at(a) == [1.1, 1.1]  # tek başına sürer, işi elinde
    put_json(a.dir / "cikan.json", {"id": "x", "kim": "a", "n": 10, "surum": 1, "tam": False})
    carry(hub, a, 5)  # ortak almış ama kart cevabı görmemiş
    work(a, 0.1)
    g = exchange(hub, a, 10)
    assert at(a) == [1.2, 1.2] and g["toplam"] == 20 and "ulaşmamıştı" in g["not"]


def test_hub_restart_keeps_the_work(tmp_path):
    hub, a = Hub(tmp_path / "h"), peer(tmp_path, "a", 1.0)
    exchange(hub, a, 0, join=True)
    work(a, 0.1)
    exchange(hub, a, 5)
    again = Hub(tmp_path / "h")
    assert float(again.w["0000"].mean()) == pytest.approx(1.1, abs=1e-3) and again.s["toplam"] == 10
    assert carry(again, a)["not"] == "yinelenen gönderi" and again.s["toplam"] == 10  # klasörde duran eski gönderi yeniden sayılmaz
    work(a, 0.1)
    assert exchange(again, a, 10)["toplam"] == 20 and at(a) == [1.2, 1.2]


def test_broken_and_wild_updates_are_refused(tmp_path):
    hub, a, b = Hub(tmp_path / "h"), peer(tmp_path, "a", 1.0), peer(tmp_path, "b")
    exchange(hub, a, 0, join=True)
    exchange(hub, b, 0, join=True)
    for i in range(6):
        work(a, 0.01)
        exchange(hub, a, i)
    keep = hub.w["0000"].copy()
    for amount in (float("nan"), 50.0):
        work(b, amount)
        g = exchange(hub, b, 9)
        assert "REDDEDİLDİ" in g["not"] and np.array_equal(hub.w["0000"], keep) and at(b) == at(a)  # bozulan kart da sağlamına döner


def test_two_cards_learn_faster_than_one(tmp_path):
    """Küçük bir problem: gürültülü gradyanla hedefe yürüyen iki kart, aynı sürede tek karttan daha yakına varır."""

    def run(names, rounds=12, k=10):
        hub, target = Hub(tmp_path / "-".join(names)), 1.0
        ps = [peer(tmp_path / "-".join(names), n) for n in names]
        g = torch.Generator().manual_seed(0)
        for p in ps:
            exchange(hub, p, 0, join=True)
        for r in range(rounds):
            for p in ps:
                with torch.no_grad():
                    for _ in range(k):
                        for x in p.params:
                            x -= 0.01 * (x - target + 0.5 * torch.randn(x.shape, generator=g))
                p.n += k
                exchange(hub, p, r + 1)
        return abs(float(hub.w["0000"].mean()) - target)

    assert run(["a", "b"]) < 0.75 * run(["a"])
