"""L40S nöbetçisi: kimse çizmiyorken eğitim, istek gelince çizim sunucusu.

Atölye ve Mihenk hep bu kapıya (19100) gelir. Çizim sunucusu açıksa istek aynen geçer; kapalıysa eğitime "dur" denir (adımı bitirip kaydeder), sunucu
açılır, bekleyen istekler sırayla çizilir. BOSTA saniye boyunca istek gelmezse sunucu kapanır, eğitim kaldığı yerden sürer.
İş yoksa sunucu hep açık kalır. Kartta aynı anda yalnız biri çalışır: bütün geçişler tek döngüde yapılır.

İşler: ~/nobet/isler/NN-ad.sh, sırayla. Kesilince kaldığı yerden sürebilen komutlar olmalı. 0: bitti (isler → biten). "dur" denmeden 3 kez üst üste
düşen iş hatalı/ klasörüne alınır. ~/nobet/DUR dosyası varken (ya da MESGUL tazeyken) eğitim başlamaz.
Durum: curl localhost:19100/durum · erken uyandır: /uyandir · günlük: ~/nobet/nobet.log
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

E = os.environ.get
D = Path(E("NOBET", str(Path.home() / "nobet")))
KAPI, IC = int(E("KAPI", "19100")), int(E("IC", "19101"))
SUNUCU = E("SUNUCU", f"bash {D}/cizim.sh")
BOSTA, ENCOK = float(E("BOSTA", "600")), float(E("ENCOK", "240"))  # boşta kalma; bir isteğin uyanmayı en çok beklemesi
# Kartı başkası kullanıyorsa bu dosyayı dakikada bir tazeler: 3 dakikadan yeniyse eğitim başlamaz, sürüyorsa kaydedip durur
MESGUL = Path(E("MESGUL", "/dev/shm/mfilm/CALISIYOR"))
KART = E("KART", "1") == "1"


def yaz(*a) -> None:
    s = time.strftime("%F %T ", time.gmtime()) + " ".join(map(str, a))
    print(s, flush=True)
    with open(D / "nobet.log", "a", encoding="utf-8") as f:
        f.write(s + "\n")


def engel() -> bool:
    try:
        return (D / "DUR").exists() or time.time() - MESGUL.stat().st_mtime < 180
    except OSError:
        return False


class Surec:
    """Kendi süreç grubunda çalışan komut: kapatınca yardımcıları da gider."""

    def __init__(self, komut: str, gunluk: Path):
        with open(gunluk, "ab") as f:
            self.p = subprocess.Popen(["bash", "-c", komut], stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
        self.t = time.time()

    def canli(self) -> bool:
        """Kabuk ölse de altındaki eğitim kaydını bitiriyor olabilir: grupta kimse kalmayana kadar canlıdır."""
        self.p.poll()
        try:
            os.killpg(self.p.pid, 0)
            return True
        except ProcessLookupError:
            return False

    def kapat(self, sure: float) -> bool:
        """Dönen: kendi isteğiyle kapandı mı."""
        t = time.time()
        try:
            os.killpg(self.p.pid, signal.SIGTERM)
            while self.canli() and time.time() - t < sure:
                time.sleep(0.2)
            iyi = not self.canli()
            if not iyi:
                os.killpg(self.p.pid, signal.SIGKILL)
                while self.canli() and time.time() - t < sure + 20:
                    time.sleep(0.2)
            return iyi
        except ProcessLookupError:
            return True


def kart_bosalsin(sure: float = 40) -> None:
    t = time.time()
    while KART and time.time() - t < sure:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        if r.returncode == 0 and int(r.stdout.split()[0]) < 12000:
            return
        time.sleep(0.5)


class Nobetci:
    def __init__(self):
        self.kosul = threading.Condition()
        self.aktif, self.son = 0, time.time()
        self.mod = "baslangic"  # acik | uyaniyor | egitim | gecis
        self.sunucu: Surec | None = None
        self.egitim: Surec | None = None
        self.is_: Path | None = None
        self.hata, self.surum, self.bekle = 0, None, 0.0

    # --- istek tarafı ---
    def gir(self) -> None:
        with self.kosul:
            self.aktif, self.son = self.aktif + 1, time.time()
            self.kosul.notify_all()

    def cik(self) -> None:
        with self.kosul:
            self.aktif, self.son = self.aktif - 1, time.time()

    def dokun(self) -> None:
        with self.kosul:
            self.son = time.time()
            self.kosul.notify_all()

    def istenen(self) -> bool:
        return self.aktif > 0 or time.time() - self.son < BOSTA

    # --- döngü ---
    def koy(self, mod: str) -> None:
        with self.kosul:
            self.mod = mod
            self.kosul.notify_all()

    def siradaki(self) -> Path | None:
        if engel() or time.time() < self.bekle:
            return None
        return min((D / "isler").glob("*.sh"), default=None)

    def saglik(self, sure: float = 5) -> dict | None:
        try:
            c = HTTPConnection("127.0.0.1", IC, timeout=sure)
            c.request("GET", "/durum")
            return json.loads(c.getresponse().read())
        except (OSError, ValueError):
            return None

    def ac(self) -> None:
        self.koy("uyaniyor")
        t = time.time()
        if self.egitim:
            iyi = self.egitim.kapat(150)
            yaz(f"egitim durdu ({self.is_.name if self.is_ else '-'}), {time.time() - t:.0f} sn", "" if iyi else "ALARM zorla kapatildi")
            self.egitim = None
            kart_bosalsin()
        t1 = time.time()
        self.sunucu = Surec(SUNUCU, D / "cizim.log")
        while time.time() - t1 < 300:
            if (s := self.saglik(3)) and s.get("hazir"):
                self.surum = s.get("surum")
                yaz(f"cizim hazir: toplam {time.time() - t:.0f} sn (acilis {time.time() - t1:.0f})")
                return self.koy("acik")
            if not self.sunucu.canli():
                break
            time.sleep(0.5)
        yaz("ALARM cizim sunucusu acilmadi, yeniden denenecek")
        self.sunucu.kapat(5)
        self.sunucu = None
        time.sleep(3)

    def egit(self, j: Path) -> None:
        with self.kosul:  # denetim ile kapanış arasına istek giremesin
            if self.istenen():
                return
            self.mod = "gecis"
        if self.sunucu:
            self.sunucu.kapat(15)
            self.sunucu = None
            kart_bosalsin()
        if self.istenen():  # tam o sırada istek geldi: eğitimi hiç başlatma
            return
        self.is_ = j
        self.egitim = Surec(f"exec bash {j}", D / f"{j.stem}.log")
        yaz(f"egitim basladi: {j.name}")
        self.koy("egitim")

    def bitti(self) -> None:
        """Eğitim biz durdurmadan sona erdi."""
        k, j, self.egitim = self.egitim.p.returncode, self.is_, None
        if k == 0:
            (D / "biten").mkdir(exist_ok=True)
            j.rename(D / "biten" / j.name)
            self.hata = 0
            yaz(f"IS BITTI: {j.name}")
            return
        self.hata = self.hata + 1 if time.time() - self.bekle < 3600 else 1
        yaz(f"HATA {j.name} dustu ({k}), {self.hata}. kez")
        self.bekle = time.time() + 30
        if self.hata >= 3:
            (D / "hatali").mkdir(exist_ok=True)
            j.rename(D / "hatali" / j.name)
            self.hata = 0
            yaz(f"ALARM {j.name} 3 kez dustu, hatali/ klasorune alindi")

    def tur(self) -> None:
        if self.sunucu and not self.sunucu.canli():
            yaz("cizim sunucusu dustu")
            self.sunucu = None
        if self.egitim and not self.egitim.canli():
            self.bitti()
        if self.istenen():
            if not self.sunucu:
                self.ac()
        elif self.egitim:
            if engel():
                self.ac()
        elif j := self.siradaki():
            self.egit(j)
        elif not self.sunucu:
            self.ac()

    def dongu(self) -> None:
        while True:
            try:
                self.tur()
            except Exception as e:  # noqa: BLE001  nöbetçi hiçbir hatada durmasın
                yaz("ALARM nobetci", repr(e)[:300])
                time.sleep(3)
            with self.kosul:
                self.kosul.wait(1)

    def kapan(self, *_: object) -> None:
        for s, t in ((self.egitim, 150), (self.sunucu, 10)):
            if s:
                s.kapat(t)
        os._exit(0)


def main() -> None:
    for x in ("isler",):
        (D / x).mkdir(parents=True, exist_ok=True)
    n = Nobetci()
    signal.signal(signal.SIGTERM, n.kapan)
    signal.signal(signal.SIGHUP, n.kapan)
    signal.signal(signal.SIGINT, n.kapan)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, *_):  # istekler günlüğe yazılmaz
            pass

        def cevap(self, kod: int, b: bytes) -> None:
            self.send_response(kod)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/uyandir":
                n.dokun()
            s = n.saglik() if n.mod == "acik" else None
            s = s or {"hazir": True, "sirada": n.aktif, "suren": False, "surum": n.surum, "saniye": None}
            self.cevap(200, json.dumps({**s, "mod": n.mod, "is": n.is_.stem if n.egitim and n.is_ else None}).encode())

        def satir(self, **o) -> None:
            self.wfile.write(json.dumps(o, ensure_ascii=False).encode() + b"\n")
            self.wfile.flush()

        def bas(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def do_POST(self):
            boy = int(self.headers.get("Content-Length") or 0)
            if self.path != "/ciz" or not 0 < boy < 8192:
                self.close_connection = True
                return self.cevap(400, b'{"neden": "bilinmiyor"}')
            govde = self.rfile.read(boy)
            n.gir()
            try:
                self.aktar(govde)
            except OSError:
                pass  # isteyen vazgeçti
            finally:
                n.cik()

        def aktar(self, govde: bytes) -> None:
            basladi, t = False, time.time()
            while n.mod != "acik":
                if not basladi:
                    self.bas()
                    basladi = True
                if time.time() - t > ENCOK:
                    return self.satir(tur="hata", neden="baglanti")
                self.satir(tur="uyaniyor", gecen=round(time.time() - t))
                with n.kosul:
                    if n.mod != "acik":
                        n.kosul.wait(2)
            c = HTTPConnection("127.0.0.1", IC, timeout=60)  # sunucu 10 saniyede bir boş satır yollar
            try:
                c.request("POST", "/ciz", govde, {"Content-Type": "application/json"})
                r = c.getresponse()
                if r.status != 200:
                    b = r.read()
                    if not basladi:
                        return self.cevap(r.status, b)
                    return self.satir(tur="hata", neden=json.loads(b).get("neden", "bilinmiyor"))
                if not basladi:
                    self.bas()
                while b := r.read1(65536):
                    self.wfile.write(b)
                    self.wfile.flush()
            except (OSError, ValueError) as e:
                if isinstance(e, BrokenPipeError):
                    raise
                if not basladi:
                    self.bas()
                self.satir(tur="hata", neden="baglanti")
            finally:
                c.close()

    s = ThreadingHTTPServer(("127.0.0.1", KAPI), H)
    s.daemon_threads = True
    threading.Thread(target=n.dongu, daemon=True).start()
    yaz(f"nobetci acildi, kapi {KAPI}, bosta {BOSTA:.0f} sn")
    s.serve_forever()


if __name__ == "__main__":
    main()
