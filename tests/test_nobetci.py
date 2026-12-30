"""Nöbetçi: sahte çizim sunucusu ve sahte eğitimle tam döngü."""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

NOBETCI = Path(__file__).parents[1] / "scripts/nobetci.py"
SAHTE = """
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
kilit = Path(sys.argv[2]); time.sleep(0.6)
assert not kilit.exists(), 'egitim calisirken sunucu acildi'
class H(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"hazir": True, "surum": "T"}).encode())
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"])); self.send_response(200); self.end_headers()
        for i in range(3): self.wfile.write(b'{"tur":"adim"}\\n'); self.wfile.flush(); time.sleep(0.1)
        self.wfile.write(b'{"tur":"bitti","dosya":"AA"}\\n')
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""
EGITIM = """
import signal, sys, time
from pathlib import Path
kayit, kilit, son = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); dur = []
signal.signal(signal.SIGTERM, lambda *_: dur.append(1)); kilit.touch()
n = int(kayit.read_text()) if kayit.exists() else 0
while n < son:
    time.sleep(0.1); n += 1
    if dur: time.sleep(0.3); kayit.write_text(str(n)); kilit.unlink(); sys.exit(3)
kayit.write_text(str(n)); kilit.unlink()
"""


def bos() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def nobet(tmp_path):
    kapi, ic = bos(), bos()
    (tmp_path / "s.py").write_text(SAHTE)
    (tmp_path / "e.py").write_text(EGITIM)
    (tmp_path / "isler").mkdir()
    env = os.environ | {"NOBET": str(tmp_path), "KAPI": str(kapi), "IC": str(ic), "BOSTA": "1.5", "KART": "0", "MESGUL": str(tmp_path / "mesgul"),
                        "SUNUCU": f"exec {sys.executable} {tmp_path}/s.py {ic} {tmp_path}/kilit"}
    p = subprocess.Popen([sys.executable, str(NOBETCI)], env=env)
    yield tmp_path, f"http://127.0.0.1:{kapi}"
    p.terminate()
    p.wait(20)


def durum(u: str) -> dict:
    try:
        return json.loads(urllib.request.urlopen(u + "/durum", timeout=5).read())
    except OSError:
        return {}


def olana_kadar(f, sure=15):
    t = time.time()
    while time.time() - t < sure:
        if f():
            return True
        time.sleep(0.1)
    return False


def ciz(u: str) -> list[dict]:
    r = urllib.request.urlopen(urllib.request.Request(u + "/ciz", b'{"istek":"x"}'), timeout=30)
    return [json.loads(x) for x in r.read().split(b"\n") if x.strip()]


def is_koy(d: Path, ad: str, son: int) -> None:
    (d / "isler" / ad).write_text(f"exec {sys.executable} {d}/e.py {d}/{ad}.kayit {d}/kilit {son}\n")


def test_tam_dongu(nobet):
    d, u = nobet
    assert olana_kadar(lambda: durum(u).get("mod") == "acik")
    is_koy(d, "01-a.sh", 100000)
    onceki = 0
    for _ in range(2):  # iki kez: durdu → çizdi → sürdü
        assert olana_kadar(lambda: durum(u).get("mod") == "egitim")
        assert olana_kadar((d / "kilit").exists)
        time.sleep(0.5)
        with ThreadPoolExecutor(4) as h:  # uyanırken üst üste gelenler
            sonuc = list(h.map(ciz, [u] * 4))
        assert len(sonuc) == 4 and all(s[-1]["tur"] == "bitti" and s[0]["tur"] == "uyaniyor" for s in sonuc)
        kayit = int((d / "01-a.sh.kayit").read_text())
        assert kayit > onceki
        onceki = kayit
    assert ciz(u)[0]["tur"] == "adim"  # açıkken bekletmez


def test_biten_ve_dusen_is(nobet):
    d, u = nobet
    is_koy(d, "01-kisa.sh", 5)
    (d / "isler/02-bozuk.sh").write_text("exit 7\n")
    assert olana_kadar(lambda: (d / "biten/01-kisa.sh").exists())
    assert olana_kadar(lambda: "HATA 02-bozuk.sh" in (d / "nobet.log").read_text())
    assert olana_kadar(lambda: durum(u).get("mod") == "acik")  # iş beklerken çizim açık
    assert ciz(u)[-1]["tur"] == "bitti"


def test_kart_baskasindayken_egitim_yok(nobet):
    d, u = nobet
    is_koy(d, "01-a.sh", 100000)
    assert olana_kadar(lambda: durum(u).get("mod") == "egitim")
    (d / "mesgul").touch()
    assert olana_kadar(lambda: durum(u).get("mod") == "acik")  # eğitim kaydedip çekildi
    assert (d / "01-a.sh.kayit").exists()
    time.sleep(3)
    assert durum(u)["mod"] == "acik"
    (d / "mesgul").unlink()
    assert olana_kadar(lambda: durum(u).get("mod") == "egitim")
