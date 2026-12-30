"""Ebruli-Edit: fotoğraftaki yazıyı Türkçe komutla değiştirir, gerisine dokunmaz; istenirse fotoğraftaki yere bakıp yeni sahne çizer (bakis.py).

Giriş fotoğrafının latenti, çizilen latentin yanına 16 kanal olarak eklenir (InstructPix2Pix yöntemi): dizi uzamaz,
eğitim yazıdan görsel eğitimi kadar hızlıdır.
Başta yeni kanalların ağırlığı sıfırdır, yani model Ebruli'nin kendisi olarak başlar. Eğitilen: LoRA ve giriş katmanı.

    python -m ebruli.edit ornek  cikti/                          # verinin nasıl göründüğü
    python -m ebruli.edit egit   cikti/edit --adim 8000 --temel lora_a+lora_b
    python -m ebruli.edit duzenle foto.jpg 'Yazıyı "Çiçekçi" yap' sonuc.png --edit cikti/edit/son --temel lora_a+lora_b
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from safetensors.torch import load_file, save_file

from .bakis import Yerler
from .config import ModelCfg
from .data.harf import SURFACE, words
from .data.text_render import COLORS, _lum, pick_font, small_caps
from .data.text_scene import fit, split_lines
from .data.turkce import upper
from .flow import predict, sample_u, shift_sigma
from .reader.data import _texture, _warp

KOMUT = ['Yazıyı "{b}" yap', 'Yazı "{b}" olsun', 'Üzerinde "{b}" yazsın', '"{a}" yerine "{b}" yaz', '"{a}" yazısını "{b}" olarak değiştir',
         'Buraya "{b}" yaz', 'Tabeladaki yazıyı "{b}" yap', 'Change the text to "{b}"', 'Replace "{a}" with "{b}"']
AYNI = ["Hiçbir şeyi değiştirme", "Olduğu gibi bırak", "Keep everything the same"]
GIRIS = "2-1"  # Z-Image'ın yama katmanının adı: 2×2 uzamsal, 1 zamansal


def harfler(b: str) -> str:
    return f". Yazının harfleri: {', '.join(' '.join(w) for w in b.split())}."


def cift(rng: random.Random, dokular: list[str], fotolar: list[str], boy: int) -> dict:
    """Aynı zemin, aynı yazı tipi, renk, yer ve eğim; yalnız yazı farklı. Dönen görsellerde başka hiçbir piksel değişmez."""
    a, b, font = words(rng), words(rng), pick_font(rng)
    while b == a:
        b = words(rng)
    if small_caps(font):
        a, b = upper(a), upper(b)
    w = h = boy
    foto = bool(fotolar) and rng.random() < 0.6
    if foto:  # gerçek fotoğrafın üstünde tabela
        im = Image.open(rng.choice(fotolar)).convert("RGB")
        k = max(w / im.width, h / im.height)
        im = im.resize((max(w, round(im.width * k)), max(h, round(im.height * k))), Image.Resampling.LANCZOS)
        x, y = rng.randint(0, im.width - w), rng.randint(0, im.height - h)
        zemin = im.crop((x, y, x + w, y + h))
        bw, bh = w * rng.uniform(0.35, 0.8), h * rng.uniform(0.12, 0.4)
        cx, cy = rng.uniform(bw / 2 + 8, w - bw / 2 - 8), rng.uniform(bh / 2 + 8, h - bh / 2 - 8)
    else:
        p = rng.choice([d for d in dokular if any(Path(d).stem.startswith(s) for s in SURFACE)] or dokular)
        t = _texture(p)
        c = rng.uniform(0.5, 1.0) * min(t.width / w, t.height / h)
        x, y = rng.uniform(0, t.width - w * c), rng.uniform(0, t.height - h * c)
        zemin = t.resize((w, h), Image.Resampling.LANCZOS, box=(x, y, x + w * c, y + h * c)).convert("RGB")
        bw, bh, cx, cy = w * rng.uniform(0.5, 0.88), h * rng.uniform(0.18, 0.55), w / 2, h / 2 + rng.uniform(-0.1, 0.1) * h
    levha = foto or rng.random() < 0.4
    ad = rng.choice(sorted(COLORS))
    isik = _lum(COLORS[ad]) if levha else float(np.asarray(zemin.convert("L").resize((16, 16))).mean())
    renk = rng.choice([c for c in sorted(COLORS) if abs(_lum(COLORS[c]) - isik) > 95] or (["beyaz"] if isik < 128 else ["siyah"]))
    egim, bukme, tohum = rng.gauss(0, 4), rng.uniform(0.0, 0.06), rng.getrandbits(32)
    pay, golge, sert = rng.uniform(0.8, 0.92), rng.random() < 0.5, rng.random() < 0.3
    parla = rng.uniform(0, 0.25)

    def kat(m: Image.Image) -> Image.Image:
        """Levha ve yazı aynı bükmeden geçer."""
        m = Image.merge("RGBA", (m, m, m, m)).rotate(egim, Image.Resampling.BICUBIC, center=(cx, cy))
        return (_warp(m, random.Random(tohum), bukme) if bukme > 0.005 else m).getchannel("A")

    if levha:
        m = Image.new("L", (w, h), 0)
        ImageDraw.Draw(m).rounded_rectangle((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), 0 if sert else boy // 60, fill=255)
        m = kat(m)
        if golge:
            zemin.paste((0, 0, 0), (boy // 120, boy // 80), m.filter(ImageFilter.GaussianBlur(boy // 90)).point(lambda v: v // 2))
        yuz = Image.new("RGB", (w, h), COLORS[ad])
        doku = zemin.filter(ImageFilter.GaussianBlur(boy // 24))  # çevrenin ışığı levhaya da düşsün
        zemin.paste(Image.blend(yuz, doku, parla), mask=m)

    def yaz(t: str) -> tuple[Image.Image, Image.Image]:
        d = ImageDraw.Draw(zemin)
        secenek = (split_lines(t, n) for n in range(1, min(3, len(t.split())) + 1))
        f, kutu, px, satir = max((fit(d, s, font, bw * pay, bh * pay) + (s,) for s in secenek), key=lambda r: r[2])
        m = Image.new("L", (w, h), 0)
        dm, ust = ImageDraw.Draw(m), cy - (kutu[3] + kutu[1]) / 2
        for i, s in enumerate(satir):
            dm.text((cx - f.getlength(s) / 2, ust + i * px * 1.25), s, font=f, fill=255)
        m = kat(m)
        im = zemin.copy()
        im.paste(Image.new("RGB", (w, h), COLORS[renk]), mask=m)
        return im, m

    (once, ma), (sonra, mb) = yaz(a), yaz(b)
    if rng.random() < 0.06:
        sonra, komut, yer = once, rng.choice(AYNI), Image.new("L", (w, h), 0)
    else:
        komut = rng.choice(KOMUT).format(a=a, b=b) + (harfler(b) if rng.random() < 0.8 else "")
        yer = Image.fromarray(np.maximum(np.asarray(ma), np.asarray(mb)))
    yer = yer.filter(ImageFilter.MaxFilter(9)).resize((w // 8, h // 8), Image.Resampling.BOX)
    return {"once": once, "sonra": sonra, "komut": komut, "yer": torch.from_numpy((np.asarray(yer, dtype=np.float32) > 8).astype(np.float32))}


def resimler(klasorler: str) -> list[str]:
    return sorted(str(f) for k in klasorler.split("+") if k for f in Path(k).rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))


class Ciftler(torch.utils.data.IterableDataset):
    def __init__(self, dokular: list[str], fotolar: list[str], boy: int, tohum: int, yerler: Yerler | None = None, pay: float = 0.0):
        self.a = (dokular, fotolar, boy)
        self.tohum, self.yerler, self.pay = tohum, yerler, pay

    def __iter__(self):
        k = torch.utils.data.get_worker_info()
        rng = random.Random(f"{self.tohum}-{k.id if k else 0}-{os.getpid()}")
        while True:
            try:
                if self.yerler and rng.random() < self.pay:
                    r = self.yerler.cift(rng, self.a[2]) | {"yer": torch.zeros(self.a[2] // 8, self.a[2] // 8)}
                else:
                    r = cift(rng, *self.a)
            except (OSError, ValueError):  # bozuk fotoğraf ya da sığmayan yazı
                continue
            px = [torch.from_numpy(np.asarray(r[n], dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1 for n in ("once", "sonra")]
            yield {"once": px[0], "sonra": px[1], "komut": r["komut"], "yer": r["yer"]}


def genislet(net) -> None:
    """Giriş katmanı 16 kanaldan 32'ye. Yama düzeni (2×2, kanal): eski kanallar yerinde kalır, yenilerin ağırlığı sıfır."""
    e = net.all_x_embedder[GIRIS]
    n, d = e.in_features // 4, e.out_features
    y = torch.nn.Linear(8 * n, d, bias=e.bias is not None, device=e.weight.device, dtype=torch.float32)
    with torch.no_grad():
        y.weight.zero_()
        for p in range(4):
            y.weight[:, p * 2 * n : p * 2 * n + n] = e.weight[:, p * n : (p + 1) * n].float()
        if e.bias is not None:
            y.bias.copy_(e.bias.float())
    net.all_x_embedder[GIRIS] = y


def model(m: ModelCfg, temel: list[str], edit: str | None, rank: int = 64):
    from peft import LoraConfig
    from peft.utils import set_peft_model_state_dict

    from .config import LoraCfg
    from .model import load_transformer
    from .t4 import fuse

    net = load_transformer(m)
    for x in temel:
        fuse(net, x)
    genislet(net)
    net.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=LoraCfg().targets, init_lora_weights="gaussian"))
    if edit:
        sd = load_file(Path(edit) / "edit.safetensors")
        net.all_x_embedder[GIRIS].load_state_dict({k.removeprefix("giris."): v.float() for k, v in sd.items() if k.startswith("giris.")})
        r = set_peft_model_state_dict(net, {k: v for k, v in sd.items() if not k.startswith("giris.")})
        if r.unexpected_keys:
            raise RuntimeError("düzenleme dosyası bu ayarla uyuşmuyor")
    ps = [p for n, p in net.named_parameters() if "lora_" in n] + list(net.all_x_embedder[GIRIS].parameters())
    for p in ps:
        p.requires_grad_(True)
        p.data = p.data.float()
    return net, ps


def kaydet(net, yol: Path, **ek) -> None:
    from peft.utils import get_peft_model_state_dict

    gecici = yol.with_name(f".{yol.name}.tmp")
    gecici.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().half().cpu().contiguous() for k, v in get_peft_model_state_dict(net).items()}
    sd |= {f"giris.{k}": v.detach().half().cpu().contiguous() for k, v in net.all_x_embedder[GIRIS].state_dict().items()}
    save_file(sd, gecici / "edit.safetensors")
    if ek:
        if shutil.disk_usage(yol.parent).free < 2.5e9:  # yer azsa eski devam dosyası önce silinir; ağırlığın kendisi durur
            (yol / "devam.pt").unlink(missing_ok=True)
        torch.save(ek, gecici / "devam.pt")
    if yol.exists():
        shutil.rmtree(yol)
    gecici.rename(yol)


def egit(a: argparse.Namespace) -> None:
    import bitsandbytes as bnb

    from .model import DTYPE, encode_image, encode_text, load_text, load_vae, scheduler_shift
    from .train import STOP, deaf, speed_up

    torch.backends.cuda.matmul.allow_tf32 = True
    out, m = Path(a.cikti), ModelCfg()
    out.mkdir(parents=True, exist_ok=True)
    son = out / "son"
    devam = torch.load(son / "devam.pt", map_location="cpu", weights_only=False) if (son / "devam.pt").exists() else None
    tok, enc = load_text(m)
    vae = load_vae(m)
    net, ps = model(m, [x for x in a.temel.split("+") if x], str(son) if devam else None, a.rank)
    speed_up(net, True, a.bellek)
    opt = bnb.optim.AdamW8bit(ps, lr=a.lr, weight_decay=0.01)
    adim = 0
    if devam:
        with torch.no_grad():
            for p, v in zip(ps, devam["agirlik"], strict=True):
                p.copy_(v)
        opt.load_state_dict(devam["opt"])
        adim = devam["adim"]
        print(f"{adim}. adımdan sürüyor", flush=True)
    dokular, fotolar = resimler(a.doku), resimler(a.foto)
    print(f"{len(dokular)} doku, {len(fotolar)} fotoğraf, {sum(p.numel() for p in ps) / 1e6:.0f} M eğitilen", flush=True)
    yerler = Yerler(a.yerler) if a.bak else None
    if yerler:
        print(f"bakarak çizme: {len(yerler.ad)} yer, {sum(map(len, yerler.g.values()))} fotoğraf, pay %{100 * a.bak:.0f}", flush=True)
    veri = iter(torch.utils.data.DataLoader(Ciftler(dokular, fotolar, a.boy, adim, yerler, a.bak), batch_size=1, num_workers=a.isci,
                                            prefetch_factor=4, worker_init_fn=deaf))
    dur: list[int] = []
    for k in STOP:  # nöbetçi "dur" deyince adım bitirilir, kaydedilir, çıkılır
        signal.signal(k, lambda n, _: dur.append(n))
    shift, t0, ilk, top = scheduler_shift(m), time.time(), adim, [0.0, 0.0]
    net.train()

    def yaz(ad: str) -> None:
        kaydet(net, out / ad, adim=adim, agirlik=[p.detach().cpu() for p in ps], opt=opt.state_dict())

    while adim < a.adim:
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (adim + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * adim / a.adim)))
        for u in sample_u(a.yigin).split(1):
            b = next(veri)
            with torch.no_grad():
                once, z = (encode_image(vae, b[k]).float() for k in ("once", "sonra"))
                r = random.random()
                text = encode_text(tok, enc, ["" if r < 0.1 else b["komut"][0]], 512)
                if 0.1 <= r < 0.13:
                    once = torch.zeros_like(once)
            sg, eps = shift_sigma(u, shift).clamp(1e-3, 1).cuda(), torch.randn_like(z)
            x = torch.cat([(1 - sg) * z + sg * eps, once], 1)
            with torch.autocast("cuda", DTYPE):
                e = (predict(net, x, sg, text, DTYPE) - (eps - z)).square().mean(1)[0]
            yer = b["yer"][0].cuda()
            w = 1 + (a.yazi_agirlik - 1) * yer
            ls = (e * w / w.mean()).mean()
            (ls / a.yigin).backward()
            top[0] += ls.item()
            top[1] += (e * yer).sum().item() / max(1.0, yer.sum().item())
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        adim += 1
        if adim % 20 == 0:
            n = 20 * a.yigin
            print(f"[{adim}] kayıp={top[0] / n:.4f} yazı={top[1] / n:.4f} {(time.time() - t0) / (adim - ilk):.2f} sn/adım",
                  f"bellek={torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            top = [0.0, 0.0]
        if adim % a.kayit == 0 or adim == a.adim or dur:
            yaz("son")
            print(f"[{adim}] kaydedildi", flush=True)
        if dur and adim < a.adim:
            print("durduruldu; aynı komut kaldığı yerden sürer", flush=True)
            raise SystemExit(3)
    print("EDIT BITTI", flush=True)


class Duzenleyici:
    def __init__(self, temel: list[str], edit: str, rank: int = 64):
        from .model import encode_text, load_text, load_vae, scheduler_shift

        m = ModelCfg()
        self.tok, self.enc = load_text(m)
        self.vae, self.shift, self.kodla = load_vae(m), scheduler_shift(m), encode_text
        self.net = model(m, temel, edit, rank)[0].eval()

    @torch.no_grad()
    def __call__(self, foto: Image.Image, komut: str, adim: int = 30, cfg: float = 4.0, tohum: int = 1) -> Image.Image:
        import re

        from .model import DTYPE, encode_image

        k = 1024 / math.sqrt(foto.width * foto.height)
        w, h = (max(256, round(s * k / 16) * 16) for s in foto.size)
        px = torch.from_numpy(np.asarray(foto.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)).permute(2, 0, 1)[None] / 127.5 - 1
        once = encode_image(self.vae, px).float()
        t = re.findall(r'"([^"]+)"', komut)
        text, bos = (self.kodla(self.tok, self.enc, [x], 512) for x in (komut + (harfler(t[-1]) if t else ""), ""))
        x = torch.randn(once.shape, generator=torch.Generator("cuda").manual_seed(tohum), device="cuda")
        s = torch.cat([shift_sigma(torch.linspace(1, 1 / adim, adim), self.shift), torch.zeros(1)]).to(x)
        with torch.autocast("cuda", DTYPE):
            for i in range(adim):
                y = torch.cat([x, once], 1)
                v, v0 = predict(self.net, y, s[i][None], text, DTYPE), predict(self.net, y, s[i][None], bos, DTYPE)
                x = x + (s[i + 1] - s[i]) * (v0 + cfg * (v - v0))
        c = self.vae.config
        o = self.vae.decode(x.float() / c.scaling_factor + c.shift_factor, return_dict=False)[0][0]
        return Image.fromarray(((o.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())


def main(argv: list[str] | None = None) -> None:
    from .train import reap

    p = argparse.ArgumentParser(prog="ebruli.edit")
    q = p.add_subparsers(dest="is_", required=True)
    o, e, d = q.add_parser("ornek"), q.add_parser("egit"), q.add_parser("duzenle")
    for x in (o, e):
        x.add_argument("cikti")
        x.add_argument("--doku", default="data/sahne", help="zemin dokuları; birden çoksa a+b")
        x.add_argument("--foto", default="data/images/pd12m_tr", help="gerçek fotoğraflar; birden çoksa a+b")
        x.add_argument("--boy", type=int, default=768)
    e.add_argument("--temel", default="", help="tabana eritilecek LoRA klasörleri: a+b+c")
    e.add_argument("--adim", type=int, default=8000)
    e.add_argument("--yigin", type=int, default=8)
    e.add_argument("--lr", type=float, default=1e-4)
    e.add_argument("--kayit", type=int, default=250)
    e.add_argument("--isci", type=int, default=4)
    e.add_argument("--bellek", type=float, default=0.5, help="derleyicinin saklayacağı ara sonuç payı; bellek yetmezse düşürün")
    e.add_argument("--yazi-agirlik", type=float, default=3.0)
    d.add_argument("foto")
    d.add_argument("komut", nargs="?", default="")
    d.add_argument("cikti")
    d.add_argument("--isler", default="", help='toplu iş: [{"ad", "foto", "komut"}] dosyası; o zaman `cikti` klasördür')
    d.add_argument("--temel", default="")
    d.add_argument("--edit", required=True)
    d.add_argument("--adim", type=int, default=30)
    d.add_argument("--tohum", type=int, default=1)
    for x in (e, d):
        x.add_argument("--rank", type=int, default=64)
    for x in (o, e):
        x.add_argument("--yerler", default="data", help="fotoğrafa bakma çiftlerinin veri klasörü (manifest.jsonl)")
        x.add_argument("--bak", type=float, default=0.0, help="örneklerin bu kadarı aynı yerin iki fotoğrafı")
    a = p.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if a.is_ == "ornek":
        rng, c = random.Random(0), Path(a.cikti)
        c.mkdir(parents=True, exist_ok=True)
        dokular, fotolar = resimler(a.doku), resimler(a.foto)
        yerler = Yerler(a.yerler) if a.bak else None
        for i in range(12):
            r = yerler.cift(rng, a.boy) if yerler and rng.random() < a.bak else cift(rng, dokular, fotolar, a.boy)
            im = Image.new("RGB", (a.boy * 2 + 8, a.boy), "white")
            im.paste(r["once"], (0, 0))
            im.paste(r["sonra"], (a.boy + 8, 0))
            im.save(c / f"{i:02d}.jpg", quality=90)
            print(i, r["komut"])
    elif a.is_ == "egit":
        try:
            egit(a)
        finally:
            reap()
    else:
        z = Duzenleyici([x for x in a.temel.split("+") if x], a.edit, a.rank)
        isler = json.loads(Path(a.isler).read_text(encoding="utf-8")) if a.isler else [{"ad": Path(a.cikti).stem, "foto": a.foto, "komut": a.komut}]
        for r in isler:
            im = z(Image.open(r["foto"]), r["komut"], a.adim, tohum=a.tohum)
            yol = Path(a.cikti) / f"{r['ad']}.png" if a.isler else Path(a.cikti)
            yol.parent.mkdir(parents=True, exist_ok=True)
            im.save(yol)
            print(yol, flush=True)


if __name__ == "__main__":
    main()
