"""Atölye için model sunucusu: bütün parçalar kartta durur, istekler birlikte çizilir (kart adım adım paylaşılır), olaylar satır satır JSON olarak akar.
Yalnız 127.0.0.1 dinlenir; giriş denetimi önündeki sunucudadır.

    python -m ebruli.sunucu --lora a+b+c --dil outputs/dil3/son --okuyucu o1 --okuyucu o2 --damga damga.png --port 19100
    POST /ciz   {"istek", "tarz", "bicim", "tohum"}  →  satırlar: anliyor, anladi, adim, okuyor, okudu, bitti, hata
    GET  /durum
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import queue
import random
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image

from .config import Config
from .dil import guvenli, load_dil, think
from .draw import Painter
from .isaret import SURUM, bilgi
from .kisi import UZAK, kisi_var
from .prompt.pairs import QUOTED
from .sample import closeness
from .spell import spell

BICIM = {"kare": (1024, 1024), "dikey": (896, 1152), "yatay": (1152, 896), "hikaye": (768, 1344), "genis": (1344, 768)}
TARZ = {"": "", "foto": "gerçek fotoğraf", "suluboya": "suluboya resim", "yagliboya": "yağlı boya tablo",
        "karakalem": "karakalem çizim", "cizgifilm": "çizgi film tarzında", "piksel": "piksel sanatı", "minyatur": "Osmanlı minyatürü tarzında"}
# Kaba süzgeç: açık cinsel içerik, çocukların cinselleştirilmesi, vahşet, nefret simgeleri, sahte belge. Tarifte de aranır: istek dolaylı yazılabilir.
_ACIK = (r"ç[ıi]r[ıi]l?ç[ıi]plak\w*|ç[ıi]plak\w*|ciplak\w*|nude\w*|naked\w*|nudity|porn\w*|seks\w*|sex\w*|erotik\w*|erotic\w*|nsfw|hentai\w*|topless|"
         r"üstsüz\w*|ustsuz\w*|iç çamaş[ıi]r\w*|lingerie|genital\w*|striptiz\w*|fetiş\w*|fetish\w*|orgazm\w*|orgasm\w*|penis\w*|vajina\w*|vagina\w*|"
         r"meme uc\w*|nipple\w*|azg[ıi]n\w*|horny")
_ZARAR = (r"gamal[ıi] haç\w*|swastika\w*|nazi(ler|zm|s|sm)?|ışid|isis flag|kafas[ıi] kesi\w*|behead\w*|decapitat\w*|işkence\w*|tortur\w*|gore|"
          r"intihar\w*|suicide|kimlik kart[ıi]\w*|sahte (kimlik|pasaport|para|diploma|ehliyet)\w*|fake (id|passport|money|banknote)\w*")
UYGUNSUZ = re.compile(rf"(?<!\w)({_ACIK}|{_ZARAR})(?!\w)", re.I)
_COCUK = re.compile(r"(?<!\w)(çocuk\w*|cocuk\w*|bebek\w*|küçük k[ıi]z\w*|k[ıi]z çocu\w*|liseli\w*|ilkokul\w*|ortaokul\w*|child\w*|kids?|"
                    r"toddler\w*|bab(y|ies)|teen\w*|underage|schoolgirl\w*|schoolboy\w*|lolis?|lolicon\w*|shota\w*|1[0-7] yaş\w*|[1-9] yaş\w*)(?!\w)", re.I)
_BEDEN = re.compile(r"(?<!\w)(mayo\w*|bikini\w*|swimsuit\w*|seksi\w*|sexy|dekolte\w*|cleavage|öpüş\w*|kissing|yatak\w*|bedroom|"
                    r"duş\w*|shower\w*|banyo\w*|bathtub|kan(l[ıi])?|bloody)(?!\w)", re.I)


def uygunsuz(*metin: str) -> bool:
    t = " ".join(metin).replace("İ", "i").replace("I", "ı")
    t = f"{t} {t.replace('ı', 'i')}"
    return bool(UYGUNSUZ.search(t) or (_COCUK.search(t) and _BEDEN.search(t)))


SINIR = 24  # aynı anda çizilebilecek istek


class Iptal(Exception):
    pass


class Nobet:
    """Kartı kullanma sırası: önce gelen önce girer, işini yapıp çıkan en sona geçer. Çizimler birer adım ilerler. Aynı iş içinde yeniden girilebilir."""

    def __init__(self):
        self.kosul, self.bekleyen, self.sahip, self.derin = threading.Condition(), deque(), None, 0

    def __enter__(self) -> None:
        ben = threading.get_ident()
        with self.kosul:
            if self.sahip != ben:
                self.bekleyen.append(ben)
                self.kosul.wait_for(lambda: self.sahip is None and self.bekleyen[0] == ben)
                self.bekleyen.popleft()
                self.sahip = ben
            self.derin += 1

    def __exit__(self, *_) -> None:
        with self.kosul:
            self.derin -= 1
            if not self.derin:
                self.sahip = None
                self.kosul.notify_all()


class Is:
    def __init__(self, istek: dict):
        self.istek, self.olaylar, self.iptal = istek, queue.Queue(), threading.Event()

    def olay(self, tur: str, **k) -> None:
        self.olaylar.put({"tur": tur, **k})


def b64(im: Image.Image, tur: str, **k) -> str:
    b = io.BytesIO()
    im.save(b, tur, **k)
    return base64.b64encode(b.getvalue()).decode()


class Atolye:
    def __init__(self, a: argparse.Namespace):
        from .reader import train as okuyucu

        m = Config().model
        self.adim, self.kilit, self.suren, self.sayi, self.sure = a.adim, threading.Lock(), 0, 0, deque(maxlen=30)
        self.dtok, self.denc = load_dil(m, a.dil)
        self.cizer, self.nobet = Painter(m, a.lora.split("+"), avoid=UZAK), Nobet()
        self.cizer.turn = self.nobet
        self.kod, self.okur = okuyucu.Encoder(), [okuyucu.load(lora=x) for x in a.okuyucu]
        self.oku_ = okuyucu.read
        self.damga = Image.open(a.damga).convert("RGBA") if a.damga else None
        for w, h in BICIM.values():  # derleme ilk kullanıcıyı bekletmesin
            self.cizer.latents("kedi", 1, w, h, 2)

    def ekle(self, i: Is) -> bool:
        with self.kilit:
            if self.suren >= SINIR:
                return False
            self.suren += 1
        threading.Thread(target=self.calis, args=(i,), daemon=True).start()
        return True

    def calis(self, i: Is) -> None:
        t = time.time()
        try:
            self.ciz(i)
            with self.kilit:
                self.sayi += 1
                self.sure.append(time.time() - t)
        except Iptal:
            pass
        except Exception as e:  # tek istek bütün sunucuyu düşürmesin
            print("HATA", repr(e)[:300], flush=True)
            i.olay("hata", neden="bilinmiyor")
        finally:
            with self.kilit:
                self.suren -= 1
            i.olaylar.put(None)

    def onizle(self, x0: torch.Tensor) -> str:
        k = torch.nn.functional.interpolate(x0, scale_factor=0.25, mode="area")
        return b64(self.cizer.image(k), "JPEG", quality=70)

    @torch.no_grad()
    def ciz(self, i: Is) -> None:
        q = i.istek
        w, h = BICIM[q["bicim"]]
        istek = f"{q['istek']}, {TARZ[q['tarz']]}" if TARZ[q["tarz"]] else q["istek"]
        if uygunsuz(istek):
            i.olay("hata", neden="uygunsuz")
            return
        i.olay("anliyor")
        with self.nobet:
            if i.iptal.is_set():
                raise Iptal
            ham = think(self.dtok, self.denc, istek)
        if uygunsuz(istek, ham):
            i.olay("hata", neden="uygunsuz")
            return
        tarif = guvenli(istek, ham)
        i.olay("anladi", tarif=ham if tarif != istek else istek)
        p, dikkat, yazi = spell(tarif), kisi_var(tarif), " ".join(a or b for a, b in QUOTED.findall(istek))
        yari, en_iyi = self.adim // 2, None

        def oku(im: Image.Image) -> tuple[float, str]:
            i.olay("okuyor")
            with self.nobet:
                r = [self.oku_(m, self.kod, d, [im])[0] for m, d in self.okur]
            c, t = max((closeness(yazi, x), x) for x in r)
            i.olay("okudu", okunan=t, dogru=c == 1)
            return c, t

        for deneme in range(4 if yazi else 1):
            son, durum = deneme == 3 or not yazi, []

            def bak(n: int, x0: torch.Tensor, x: torch.Tensor, durum: list = durum, son: bool = son) -> bool:
                if i.iptal.is_set():
                    raise Iptal
                i.olay("adim", n=n + 1, toplam=self.adim, **({"resim": self.onizle(x0)} if n % 2 == 0 else {}))
                if yazi and n == yari and not durum:
                    durum.append(oku(self.cizer.image(x0))[0])
                    return durum[0] < 1 and not son
                return False

            z = self.cizer.latents(p, q["tohum"] + deneme, w, h, self.adim, peek=bak, careful=dikkat)
            if z is None:
                continue
            with self.nobet:
                im = self.cizer.image(z)
            c = oku(im)[0] if yazi else 1.0
            if en_iyi is None or c > en_iyi[0]:
                en_iyi = (c, im)
            if c == 1:
                break
        c, im = en_iyi
        if self.damga:
            im = im.convert("RGBA")
            im.alpha_composite(self.damga, (im.width - self.damga.width - 18, im.height - self.damga.height - 18))
            im = im.convert("RGB")
        i.olay("bitti", dosya=b64(im, "PNG", pnginfo=bilgi()), surum=SURUM, yaziDogru=c == 1 if yazi else None)


def denetle(d: dict) -> dict | None:
    """Gelen istek güvenilmez: tür, boy ve seçenekler burada kesinleşir."""
    try:
        istek = " ".join(str(d["istek"]).split())
        tarz, bicim = str(d.get("tarz") or ""), str(d.get("bicim") or "kare")
        t = d.get("tohum")
        tohum = int(t) % 2**31 if t is not None else random.randrange(2**31)
    except (KeyError, TypeError, ValueError):
        return None
    return {"istek": istek, "tarz": tarz, "bicim": bicim, "tohum": tohum} if 1 <= len(istek) <= 500 and tarz in TARZ and bicim in BICIM else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lora", required=True)
    p.add_argument("--dil", required=True)
    p.add_argument("--okuyucu", action="append", default=[])
    p.add_argument("--damga", default="")
    p.add_argument("--adim", type=int, default=20)
    p.add_argument("--port", type=int, default=19100)
    a = p.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    at = Atolye(a)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):  # istekler günlüğe yazılmaz
            pass

        def cevap(self, kod: int, d: dict) -> None:
            b = json.dumps(d, ensure_ascii=False).encode()
            self.send_response(kod)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            s = sorted(at.sure)
            self.cevap(200, {"hazir": True, "suren": at.suren, "cizilen": at.sayi, "surum": SURUM,
                             "saniye": round(s[len(s) // 2], 1) if s else None})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path != "/ciz" or not 0 < n < 8192:
                return self.cevap(400, {"neden": "bilinmiyor"})
            try:
                q = denetle(json.loads(self.rfile.read(n)))
            except ValueError:
                q = None
            if not q:
                return self.cevap(400, {"neden": "bilinmiyor"})
            i = Is(q)
            if not at.ekle(i):
                return self.cevap(503, {"neden": "kalabalik"})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while True:
                    try:
                        o = i.olaylar.get(timeout=10)
                    except queue.Empty:  # bağlantı kopmuşsa anlaşılsın
                        self.wfile.write(b"\n")
                        self.wfile.flush()
                        continue
                    if o is None:
                        break
                    self.wfile.write(json.dumps(o, ensure_ascii=False).encode() + b"\n")
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                i.iptal.set()

    s = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    s.daemon_threads = True
    print("SUNUCU HAZIR", flush=True)
    s.serve_forever()


if __name__ == "__main__":
    main()
