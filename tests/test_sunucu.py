"""Kartı paylaşma nöbeti: çizimler birer adım ilerler, iç içe girilebilir, hata nöbeti kilitlemez."""

import threading
import time

import pytest

pytest.importorskip("torch")
from ebruli.sunucu import Nobet  # noqa: E402


def test_cizimler_birer_adim_ilerler():
    n, iz, hazir = Nobet(), [], threading.Barrier(3)

    def is_(ad):
        hazir.wait()
        for _ in range(6):
            with n, n:  # iç içe
                iz.append(ad)
                time.sleep(0.01)

    ts = [threading.Thread(target=is_, args=(a,)) for a in "abc"]
    [t.start() for t in ts]
    [t.join(5) for t in ts]
    assert len(iz) == 18
    assert all(len(set(iz[k:k + 3])) == 3 for k in range(3, 15, 3))


def test_hata_nobeti_birakir():
    n = Nobet()
    with pytest.raises(ValueError), n:
        raise ValueError
    t = threading.Thread(target=lambda: n.__enter__())
    t.start()
    t.join(2)
    assert not t.is_alive()
