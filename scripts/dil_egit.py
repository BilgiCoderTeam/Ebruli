"""Metin kodlayıcının (Qwen3-4B, Z-Image'ın kendi parçası) Türkçe isteği İngilizce düşünmesini sağlayan LoRA. Görsel modele dokunmaz, ek model gerekmez.

Hedef cümle özgün İngilizce açıklama (PD12M), girdi onun Türkçe çevirisi: model makine çevirisi üretmeyi değil, özgün İngilizceyi öğrenir.

    python scripts/dil_egit.py egit outputs/dil --adim 6000
    python scripts/dil_egit.py dene outputs/dil/son isler.json cikti.json
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ebruli.config import Config
from ebruli.dil import ascii_tr, load_dil, soru, think


def veri(rng: random.Random, dosya: str) -> tuple[list, list]:
    """(eğitim, ölçüm). Yazılı sahneler tırnağı korumayı, kültür açıklamaları özel adları öğretir."""
    from ebruli.data.manifest import read

    genel = [(r["tr"], r["en"]) for r in map(json.loads, open(dosya, encoding="utf-8"))]
    ing = {r["id"]: r["en"] for r in map(json.loads, open("data/ingilizce.jsonl", encoding="utf-8")) if r.get("en")}
    ozel = [(t, e) for r in read("data/manifest.jsonl") if r.source in ("yazi_sahne", "commons", "commons_ara", "ebru") and r.id in ing
            for t, e in zip(r.tr, ing[r.id], strict=False) if t.count('"') == e.count('"')]
    rng.shuffle(genel)
    rng.shuffle(ozel)
    print(f"genel {len(genel)}, özel {len(ozel)}", flush=True)
    return [genel[400:], ozel[100:]], genel[:400] + ozel[:100]


def yanlis(t: str, rng: random.Random) -> str:
    """Bir sözcükte tek yazım hatası: harf düşer, ikilenir ya da yanındakiyle yer değişir. İlk harf durur: okuyan da onunla tanır."""
    k = t.split(" ")
    i = rng.choice([j for j, w in enumerate(k) if len(w) >= 5 and w.isalpha()] or [-1])
    if i < 0:
        return t
    w, n = k[i], rng.randrange(1, len(k[i]) - 1)
    k[i] = rng.choice([w[:n] + w[n + 1:], w[:n] + w[n] + w[n:], w[:n] + w[n + 1] + w[n] + w[n + 2:]])
    return " ".join(k)


def bozuk(t: str, rng: random.Random) -> str:
    """Kullanıcı gibi: küçük harf, noktasız, bazen Türkçe harfsiz. Tırnaklı yazıya dokunulmaz."""
    u = rng.random()
    if '"' in t or u > 0.35:
        return t
    if rng.random() < 0.4:
        t = yanlis(t, rng)
    t = t.replace("I", "ı").replace("İ", "i").lower().replace(",", "" if rng.random() < 0.5 else ",")
    return ascii_tr(t) if u < 0.12 else t


def egit(out: Path, adim: int, lr: float, tokens: int, bas: str, dosya: str, pay: float, ekler: list[str] | None = None) -> None:
    from peft import LoraConfig, PeftModel, get_peft_model

    rng = random.Random(0)
    tok, enc = load_dil(Config().model, None)
    enc.gradient_checkpointing_enable()
    enc.enable_input_require_grads()
    parts = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    enc = PeftModel.from_pretrained(enc, bas, is_trainable=True) if bas else get_peft_model(enc, LoraConfig(r=32, lora_alpha=32, target_modules=parts))
    ps = [p for p in enc.parameters() if p.requires_grad]
    for p in ps:
        p.data = p.data.float()
    head = enc.get_base_model().embed_tokens.weight.detach()
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=0.01, fused=True)
    (genel, ozel), olcum = veri(rng, dosya)
    ek = [([(x["tr"], x["en"]) for x in map(json.loads, open(f, encoding="utf-8"))], float(p)) for f, p in (e.split(":") for e in ekler or [])]

    def kodla(t: str, e: str) -> tuple[list, int]:
        a = tok(soru(tok, t), add_special_tokens=False).input_ids
        return a + tok(e, add_special_tokens=False).input_ids + [tok.eos_token_id], len(a)

    def kayip(rows: list) -> torch.Tensor:
        n = max(len(x) for x, _ in rows)
        ids = torch.full((len(rows), n), tok.pad_token_id)
        mask, hedef = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
        for i, (x, a) in enumerate(rows):
            ids[i, : len(x)], mask[i, : len(x)] = torch.tensor(x), 1
            hedef[i, a - 1 : len(x) - 1] = True
        ids, mask, hedef = ids.cuda(), mask.cuda(), hedef.cuda()
        with torch.autocast("cuda", torch.bfloat16):
            h = enc(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[hedef]
            logits = h @ head.T
        return F.cross_entropy(logits.float(), ids.roll(-1, 1)[hedef])

    @torch.no_grad()
    def olc() -> tuple[float, float]:
        enc.eval()
        r = [kodla(*x) for x in olcum]
        v = [sum(kayip(r[i : i + 25]).item() for i in range(a, b, 25)) / ((b - a) // 25) for a, b in ((0, 400), (400, 500))]
        enc.train()
        return v[0], v[1]

    out.mkdir(parents=True, exist_ok=True)
    print("[0] ölçüm", olc(), flush=True)
    t0, top = time.time(), 0.0
    for k in range(1, adim + 1):
        rows, uzun = [], 0
        while (len(rows) + 1) * uzun < tokens:  # yığın token sayısına göre
            u, kume = rng.random(), ozel if rng.random() < pay else genel
            for x, p in ek:
                if 0 <= u < p:
                    kume = x
                u -= p
            t, e = rng.choice(kume)
            if rng.random() < 0.04:
                t = e  # İngilizce gelirse olduğu gibi kalsın
            rows.append(kodla(bozuk(t, rng), e))
            uzun = max(uzun, len(rows[-1][0]))
        for g in opt.param_groups:
            g["lr"] = lr * min(1, k / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * k / adim)))
        ls = kayip(rows)
        ls.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        top += ls.item()
        if k % 50 == 0:
            print(f"[{k}] kayıp={top / 50:.4f} yığın={len(rows)} {(time.time() - t0) / k:.2f} sn/adım",
                  f"bellek={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
            top = 0.0
        if k % 500 == 0 or k == adim:
            print(f"[{k}] ölçüm", olc(), flush=True)
            enc.save_pretrained(out / "son")
    print("DIL BITTI", flush=True)


def dene(lora: str, isler: Path, cikti: Path) -> None:
    tok, enc = load_dil(Config().model, None if lora == "-" else lora)
    rows = json.loads(isler.read_text(encoding="utf-8"))
    rows = [{**r, "tr": r["istem"], "istem": think(tok, enc, r["istem"])} for r in rows]
    cikti.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    for r in rows:
        print(r["tr"], "|", r["istem"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("is_", metavar="is", choices=["egit", "dene"])
    p.add_argument("yol")
    p.add_argument("isler", nargs="?", type=Path)
    p.add_argument("cikti", nargs="?", type=Path)
    p.add_argument("--adim", type=int, default=6000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--tokens", type=int, default=6000)
    p.add_argument("--bas", default="", help="sürdürülecek LoRA")
    p.add_argument("--veri", default="data/ceviri.jsonl")
    p.add_argument("--ozel", type=float, default=0.15, help="yazı ve kültür örneklerinin payı")
    p.add_argument("--ek", action="append", default=[], help="ek ders, dosya:pay (ad_ciftleri.py, sozcuk_ciftleri.py)")
    a = p.parse_args()
    if a.is_ == "egit":
        egit(Path(a.yol), a.adim, a.lr, a.tokens, a.bas, a.veri, a.ozel, a.ek)
    else:
        dene(a.yol, a.isler, a.cikti)
