"""Birden çok kart aynı LoRA'yı birlikte eğitir; kartlar farklı hızda olabilir, sonradan katılabilir, habersiz kopabilir.

Her kart birkaç dakikada bir, son ortak ağırlıktan bu yana öğrendiğini (`fark`) klasörüne bırakır. Ortak (halley'de çalışır) farkı ortak
ağırlığa ekler, güncelini hemen geri verir; kimse kimseyi beklemez. Cevap gelmezse kart tek başına sürer, sonraki eşitlemede yine dener.

Klasör: cikan.json + cikan.safetensors (kart → ortak), gelen.json + gelen.safetensors (ortak → kart). Önce ağırlık, sonra json yazılır.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def put_json(p: Path, d: dict) -> None:
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d), encoding="utf-8")
    t.rename(p)


def get_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


class Peer:
    """Eğitim sürecinin içindeki taraf."""

    def __init__(self, folder: str | Path, name: str, params: list, shadow: list, wait: float = 300):
        self.dir, self.name, self.params, self.shadow, self.wait = Path(folder), name, params, shadow, wait
        self.dir.mkdir(parents=True, exist_ok=True)
        self.base = [p.detach().float().cpu().clone() for p in params]
        self.version, self.done, self.n = 0, 0, 0  # ortak sürüm, bütün kartların toplam adımı, son eşitlemeden beri bizim adımımız

    @property
    def position(self) -> int:
        return self.done + self.n

    def join(self) -> dict:
        """Başlarken: ortak ağırlık varsa onu al, yoksa bizimki ortak ağırlık olsun."""
        return self._exchange(whole=True)

    def sync(self) -> dict:
        return self._exchange(whole=self.version == 0)

    def _exchange(self, whole: bool) -> dict:
        from safetensors.torch import save_file

        t0, key = time.time(), f"{self.name}-{time.time_ns()}"
        # Fark fp16'da yarı yer tutar, küçük sayılarda hassasiyeti yeter; ağırlığın kendisi fp32 gider
        out = {f"{i:04d}": p.detach().float().cpu() if whole else (p.detach().float().cpu() - b).half()
               for i, (p, b) in enumerate(zip(self.params, self.base, strict=True))}
        tmp = self.dir / "cikan.tmp"
        save_file(out, tmp)
        tmp.rename(self.dir / "cikan.safetensors")
        put_json(self.dir / "cikan.json", {"id": key, "kim": self.name, "n": self.n, "surum": self.version, "tam": whole})
        while time.time() - t0 < self.wait:
            g = get_json(self.dir / "gelen.json")
            if g and g["cevap"] == key:
                self._take(g)
                return {"esit": self.version, "toplam": self.done, "pay": g["pay"], "kart": g["kart"], "esit_sn": round(time.time() - t0, 1)}
            time.sleep(0.2 if self.wait < 5 else 1)
        (self.dir / "cikan.json").unlink(missing_ok=True)
        return {"uyari": f"ortaktan {self.wait:.0f} sn cevap gelmedi, tek başına sürüyor"}

    def _take(self, g: dict) -> None:
        import torch
        from safetensors.torch import load_file

        new = load_file(self.dir / "gelen.safetensors")
        with torch.no_grad():
            for i, (p, s, b) in enumerate(zip(self.params, self.shadow, self.base, strict=True)):
                v = new[f"{i:04d}"].to(p)
                m = s + (v - p)  # ortalama ağırlık da aynı kadar kayar; kartınki bozulmuşsa ortağınki alınır
                s.copy_(torch.where(torch.isfinite(m), m, v))
                p.copy_(v)
                b.copy_(v)
        self.version, self.done, self.n = g["surum"], g["toplam"], 0


class Hub:
    """Ortak ağırlığın sahibi. Her birleştirmeden sonra diske yazar; yeniden başlarsa kaldığı yerden sürer."""

    def __init__(self, store: str | Path, active: float = 2400):
        self.dir, self.active = Path(store), active
        self.dir.mkdir(parents=True, exist_ok=True)
        self.w: dict[str, np.ndarray] | None = None
        self.s = get_json(self.dir / "ortak.json") or {"surum": 0, "toplam": 0, "kartlar": {}}
        self.last: dict[str, dict[str, np.ndarray]] = {}
        if (f := self.dir / "ortak.safetensors").exists():
            from safetensors.numpy import load_file

            self.w = load_file(f)

    def merge(self, m: dict, d: dict[str, np.ndarray], now: float | None = None) -> dict:
        """Kartın gönderdiğini ortak ağırlığa katar; kartın alacağı json'u döndürür (`self.w` ağırlığın kendisi)."""
        now, k, cards = now or time.time(), m["kim"], self.s["kartlar"]
        old, note = cards.get(k), ""
        if old and old.get("id") == m["id"]:  # ortak yeniden başlayınca aynı gönderiyi bir daha görür: yalnız cevabı yinele
            return {**old["cevap"], "not": "yinelenen gönderi"}
        n_active = sum(now - c["zaman"] < self.active for a, c in cards.items() if a != k) + 1
        share = n_active**-0.4  # iki kart birden aynı yanlışı düzeltir: toplamı alınırsa fazla gider, ortalaması alınırsa hız kazandırmaz
        bad = not all(np.isfinite(x).all() for x in d.values())
        size = float(np.sqrt(sum(float(np.square(x, dtype=np.float64).sum()) for x in d.values()))) / max(1, m["n"]) ** 0.5
        if self.w is None:
            if not m["tam"] or bad:
                raise ValueError("ortak ağırlık yok, kartınki de kullanılamaz")
            self.w, n = {a: x.astype(np.float32) for a, x in d.items()}, m["n"]
        elif m["tam"]:
            n, note = 0, "katıldı"
        elif bad or (len(self.s.get("boy", [])) >= 6 and size > 6 * float(np.median(self.s["boy"]))):
            n, note = 0, f"REDDEDİLDİ (bozuk sayı: {bad}, büyüklük {size:.3g})"
        else:
            n, c = m["n"], {a: np.float32(share) * x for a, x in d.items()}
            if old and old["taban"] == m["surum"]:  # önceki cevabımız ulaşmamış: aynı işi iki kez sayma
                if k in self.last:
                    for a, x in self.last[k].items():
                        self.w[a] -= x
                else:  # ortak yeniden başlamış, eski katkı bellekte yok: yalnız yeni kısmı ekle
                    c = {a: x * np.float32(max(0, n - old["n"]) / max(1, n)) for a, x in c.items()}
                self.s["toplam"] -= old["n"]
                note = "önceki cevap ulaşmamıştı"
            for a, x in c.items():
                self.w[a] += x
            self.last[k] = c
            self.s["boy"] = (self.s.get("boy", []) + [size])[-20:]
        self.s["surum"] += 1
        self.s["toplam"] += n
        reply = {"cevap": m["id"], "surum": self.s["surum"], "toplam": self.s["toplam"], "pay": round(share, 2), "kart": n_active, "not": note}
        cards[k] = {"id": m["id"], "zaman": now, "taban": m["surum"], "n": n, "toplam": (old or {}).get("toplam", 0) + n, "cevap": reply}
        self.save()
        return reply

    def save(self) -> None:
        from safetensors.numpy import save_file

        t, f = self.dir / "ortak.tmp", self.dir / "ortak.safetensors"
        save_file(self.w, t)
        if f.exists():
            f.replace(self.dir / "ortak-onceki.safetensors")
        t.rename(f)
        put_json(self.dir / "ortak.json", self.s)
