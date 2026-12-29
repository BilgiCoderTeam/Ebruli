"""Z-Image LoRA eğitimi; tek 48 GB GPU (L40S) için.

Görseller GPU'dan tek tek geçer, gradyan adım boyunca birikir. Yığın halinde geçerlerse açıklamalar farklı uzunlukta olduğu
için dikkat maskesi gerekir, maske de flash attention'ı kapatır: 1024 px'te derlemeyle birlikte 0,32 yerine 0,99 görsel/sn (DEVLOG, 26 Aralık 2026).
Bellek: transformer bf16 ~12,3 GB + metin kodlayıcı ~8 GB sabit; kalanı etkinleştirmelere kalır. VAE eğitimde yüklenmez.
Metin GPU'da anında kodlanır: her adımda farklı açıklama kullanılabilir, diskte yüzlerce GB gömme tutulmaz.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import random
import shutil
import signal
import time
import zlib
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data.dataset import BucketSampler, LatentDataset, collate, text_weight
from .data.sources import SYNTHETIC
from .data.tercih import worse_of
from .flow import anchored, anchored_loss, distill_loss, flow_loss, match_loss, pull, rollout, sample_u, shift_sigma, text_error, to_sigma, velocity
from .model import DTYPE, encode_image, encode_text, fuse, load_text, load_transformer, load_vae, scheduler_shift
from .ortak import Peer

ONLY_TEXT = 1e6
PAIR_U = (0.30, 0.87)  # σ 0,72-0,975 (shift 6): altında harf zaten görünür, üstünde yazının yeri bile belli değildir; oralarda iki tarif ayırt edilemez


def lr_at(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def speed_up(net, compiled: bool, budget: float) -> None:
    if not compiled:
        net.enable_gradient_checkpointing()
        return
    import torch._dynamo as dynamo
    import torch._functorch.config as functorch

    # Bloklar aynı kodu paylaşır; tür, kip ve boy çeşitleri varsayılan 8 sürüm sınırını aşar. Aşınca torch sessizce
    # derlemesiz yola düşer ve bellek taşar: sınır yükseltildi, yine aşılırsa hata versin.
    dynamo.config.recompile_limit, dynamo.config.accumulated_recompile_limit = 128, 4096
    dynamo.config.fail_on_recompile_limit_hit = True
    # Yeniden hesaplamayı derleyici seçer. Ayrıca gradient checkpointing AÇMAYIN: ikisi birlikte CheckpointError verir.
    functorch.activation_memory_budget = budget
    net.compile_repeated_blocks(dynamic=True)


STOP = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


def deaf(_: int = 0) -> None:
    """Veri okuyan yardımcı süreçler kapatma işaretini duymasın: makine kapanırken onlar önce ölürse ana süreç kaydedemeden çöker."""
    for k in STOP:
        signal.signal(k, signal.SIG_IGN)


def reap() -> None:
    """İşareti duymayan yardımcılar çıkışta ana süreci sonsuza dek bekletmesin."""
    for w in multiprocessing.active_children():
        w.kill()


class Ema:
    def __init__(self, params: list[torch.nn.Parameter], decay: float):
        self.params, self.decay, self.n = params, decay, 0
        self.shadow = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self) -> None:
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(self.shadow, [p.detach() for p in self.params], 1 - d)

    @torch.no_grad()
    def swap(self) -> None:
        for s, p in zip(self.shadow, self.params, strict=True):
            t = p.detach().clone()
            p.copy_(s)
            s.copy_(t)


class Trainer:
    def __init__(self, cfg: Config):
        from peft import LoraConfig

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 destekli CUDA GPU gerekli")
        torch.manual_seed(cfg.train.seed + zlib.crc32(cfg.train.share.encode()) % 100_000)  # her kart başka gürültü görsün
        torch.backends.cuda.matmul.allow_tf32 = True
        self.cfg, t = cfg, cfg.train
        self.out = Path(t.output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.train_ds, self.val_ds = LatentDataset(cfg, "train"), LatentDataset(cfg, "val")
        self.shift = t.shift or scheduler_shift(cfg.model)
        self.tok, self.enc = load_text(cfg.model)
        self.vae = load_vae(cfg.model) if cfg.data.harf else None
        self.net = load_transformer(cfg.model)
        for x in filter(None, t.fuse.split("+")):
            fuse(self.net, x)
        lo = cfg.lora
        self.net.add_adapter(LoraConfig(r=lo.rank, lora_alpha=lo.alpha, lora_dropout=lo.dropout, target_modules=lo.targets, init_lora_weights="gaussian"))
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        self.lora = [m for m in self.net.modules() if hasattr(m, "_disable_adapters")]
        for p in self.params:
            p.data = p.data.float()  # küçük güncellemeler bf16'da yuvarlanıp kaybolmasın
        if t.init_from:
            self._load_lora(t.init_from)
        speed_up(self.net, t.compile, t.memory_budget)
        if t.optimizer == "adamw8bit":
            import bitsandbytes as bnb

            self.opt = bnb.optim.AdamW8bit(self.params, lr=t.lr, weight_decay=t.weight_decay)
        else:
            self.opt = torch.optim.AdamW(self.params, lr=t.lr, weight_decay=t.weight_decay, fused=True)
        self.ema = Ema(self.params, t.ema_decay)
        self.peer = Peer(self.out / "ortak", t.share, self.params, self.ema.shadow) if t.share else None
        self.step, self.best, self.bad, self.stop, self.probe = 0, math.inf, 0, "", []
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")

    # --- kayıt ---
    def _load_lora(self, path: str) -> None:
        from diffusers import ZImagePipeline
        from peft import set_peft_model_state_dict

        sd = {k.removeprefix("transformer."): v for k, v in ZImagePipeline.lora_state_dict(path).items()}
        r = set_peft_model_state_dict(self.net, sd)
        if r.unexpected_keys or any("lora_" in k for k in r.missing_keys):
            raise RuntimeError(f"{path} bu LoRA ayarıyla uyuşmuyor")

    def _steps(self) -> list[Path]:
        return sorted(self.out.glob("step-*"), key=lambda p: int(p.name[5:]))

    def _save(self, name: str) -> Path | None:
        """Önce geçici klasöre yazar, sonra adını değiştirir: yarım kayıt oluşmaz. Kayıt sorunu eğitimi düşürmez, sağlam kaydı da ezmez."""
        if not all(torch.isfinite(x).all() for x in (*self.params, *self.ema.shadow)):
            self._log(uyari=f"{name} kaydedilmedi: ağırlıkta bozuk sayı var, son sağlam kayıt duruyor")
            if name == "last":
                raise RuntimeError("ağırlıkta bozuk sayı var")  # egitim.sh son sağlam kayıttan sürdürür
            return None
        size = sum(p.numel() for p in self.params) * 4  # fp32 LoRA; adım kaydı: LoRA + ağırlık + EMA + iyileştirici ≈ 4 katı
        need = int(size * (4 if name.startswith("step-") else 1.1))
        if (name == "last" or self.peer) and shutil.disk_usage(self.out).free < need:
            for old in self._steps():  # bitmiş model devam kaydından değerli; ortak eğitimde ağırlığın son hâli merkezde de durur
                shutil.rmtree(old)
        try:
            if (free := shutil.disk_usage(self.out).free) < need:
                raise OSError(f"boş yer {free / 1e9:.1f} GB, gereken {need / 1e9:.1f} GB")
            return self._write(name)
        except (OSError, RuntimeError) as e:  # torch.save dolu diskte RuntimeError verir
            shutil.rmtree(self.out / f".{name}.tmp", ignore_errors=True)
            self._log(uyari=f"{name} kaydedilemedi: {e}")
            if name == "last":
                raise
            return None

    def _write(self, name: str) -> Path:
        from diffusers import ZImagePipeline
        from peft.utils import get_peft_model_state_dict

        d, tmp = self.out / name, self.out / f".{name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        self.ema.swap()
        try:
            ZImagePipeline.save_lora_weights(str(tmp), transformer_lora_layers=get_peft_model_state_dict(self.net))
        finally:
            self.ema.swap()
        if name.startswith("step-"):
            torch.save({"step": self.step, "best": self.best, "bad": self.bad, "params": [p.detach().cpu() for p in self.params],
                        "ema": [s.cpu() for s in self.ema.shadow], "ema_n": self.ema.n, "opt": self.opt.state_dict()}, tmp / "state.pt")
        os.sync()  # elektrik giderse adı değişmiş ama içi boş dosya kalmasın
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        for old in self._steps()[: -self.cfg.train.keep_checkpoints]:
            shutil.rmtree(old)
        return d

    def _on_signal(self, num: int, _frame) -> None:
        """Makine kapanırken ya da oturum kapatılırken: sıradaki adım bitince kaydet ve çık. İkinci işarette hemen çıkar."""
        self.stop = signal.Signals(num).name
        signal.signal(num, signal.SIG_DFL)

    def resume(self) -> None:
        s = None
        for d in reversed(self._steps()):
            try:
                s = torch.load(d / "state.pt", map_location="cpu", weights_only=True)
                if not all(torch.isfinite(x).all() for x in (*s["params"], *s["ema"])):
                    raise ValueError("ağırlıkta bozuk sayı var")
                break
            except Exception as e:  # noqa: BLE001  bozuk kayıtta türü ne olursa olsun bir öncekine geç
                s = None
                self._log(uyari=f"{d.name} açılamadı ({type(e).__name__}: {e}); bir önceki kayda bakılıyor")
        if s is None:
            return
        with torch.no_grad():
            for p, v in zip(self.params, s["params"], strict=True):
                p.copy_(v)
            for p, v in zip(self.ema.shadow, s["ema"], strict=True):
                p.copy_(v)
        self.opt.load_state_dict(s["opt"])
        self.step, self.best, self.bad, self.ema.n = s["step"], s["best"], s["bad"], s["ema_n"]
        print(f"{self.step}. adımdan sürüyor")

    def _log(self, **kw) -> None:
        with open(self.out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": self.step, **kw}, ensure_ascii=False) + "\n")
        print(" ".join([f"[{self.step}]", *(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items())]), flush=True)

    @contextmanager
    def _base(self):
        """LoRA kapalı: taban modelin kendisi. diffusers'ın disable_adapters'ı her seferinde requires_grad'ı da değiştirir."""
        for m in self.lora:
            m._disable_adapters = True
        try:
            yield
        finally:
            for m in self.lora:
                m._disable_adapters = False

    def _loss(self, b: dict, sigma: torch.Tensor, noise: torch.Tensor, check: float = 0.0) -> torch.Tensor:
        """Yığın tek görseldir (bkz. dosya başı). `check`: doğrulamada yazı bölgesinin ağırlığı; 1 ağırlıksız, ONLY_TEXT yalnız yazı."""
        ref, n, t, src, m = b["ref"][0], self.cfg.data.max_tokens, self.cfg.train, b["source"][0], b["mask"][0]
        s, photo, boost = sigma.item(), src not in SYNTHETIC and src not in t.distill, check or t.text_boost
        if m is not None and s < t.text_ring:
            m = (m == 1).float()  # yerleşim belli olduktan sonra çevrenin dokusu da taban modelden
        if ref and photo and s >= t.anchor_photo:
            ref = None  # fotoğrafta konu ve biçim veriden
        text = encode_text(self.tok, self.enc, b["caption"] + ([] if ref is None else [ref]), n)
        z = b["z"].cuda(non_blocking=True)
        with torch.autocast("cuda", DTYPE):
            if ref is None:
                w = None if m is None else text_weight(m, boost)[None].cuda()
                return flow_loss(self.net, z, noise.to(z), sigma.cuda(), text, DTYPE, w)
            if t.anchor and m is not None and s >= t.anchor_text:
                return anchored_loss(self.net, self._base, z, noise.to(z), sigma.cuda(), text[:1], text[1:], DTYPE, m[None].cuda(),
                                     boost, t.distill_weight)
            loss = distill_loss(self.net, self._base, z, noise.to(z), sigma.cuda(), text[:1], text[1:], DTYPE)
            return loss if check else loss * t.distill_weight

    def _latent(self, b: dict) -> dict:
        """Harf çifti piksel olarak gelir."""
        return {**b, "z": encode_image(self.vae, b["z"]).float()} if b["z"].shape[1] == 3 else b

    def _gap(self, b: dict, sigma: torch.Tensor, noise: torch.Tensor) -> tuple:
        """Tek harfi yanlış tarifin, iki yazının ayrıldığı yerdeki hatası; eğimsiz. Dönen: metinler, x0, gürültü, σ, maske, ayrılan yer, hedef, hata."""
        n, m, z, eps = self.cfg.data.max_tokens, b["mask"][0], b["z"].cuda(), noise.cuda()
        if sigma.item() < self.cfg.train.text_ring:
            m = (m == 1).float()
        text = encode_text(self.tok, self.enc, [b["caption"][0], b["neg"][0], b["ref"][0]], n)
        m, d, goal, s = m[None].cuda(), b["diff"][0][None].cuda(), (eps - z).float(), sigma.cuda()
        with torch.no_grad(), torch.autocast("cuda", DTYPE):
            wrong = text_error(velocity(self.net, z, eps, s, text[1:2], DTYPE), goal, d)
        return text, z, eps, s, m, d, goal, wrong

    def _pair_step(self, b: dict, sigma: torch.Tensor, noise: torch.Tensor, n: int) -> torch.Tensor:
        """Harf çifti: görseldekini söyleyen tarif yaklaşır, tek harfi farklı olan uzaklaşır. Geri yayılım iki parçada: bellekte hep tek geçiş durur."""
        t = self.cfg.train
        text, z, eps, s, m, d, goal, wrong = self._gap(b, sigma, noise)
        with torch.autocast("cuda", DTYPE):
            with torch.no_grad(), self._base():
                base = velocity(self.net, z, eps, s, text[2:], DTYPE)
            v = velocity(self.net, z, eps, s, text[:1], DTYPE)
        right = text_error(v, goal, d)
        c = t.push * pull((wrong - right).detach(), t.push_tau)
        loss = anchored(v, goal, base, m, t.text_boost, t.distill_weight) + c * right
        (loss.mean() / n).backward()
        if c.item() > 0.03 * t.push:  # zaten ayırt ediyorsa ikinci geçişe gerek yok
            with torch.autocast("cuda", DTYPE):
                w = velocity(self.net, z, eps, s, text[1:2], DTYPE)
            (-(c * text_error(w, goal, d)).mean() / n).backward()
        return loss.detach().mean() / n

    def _gain(self, z: torch.Tensor, eps: torch.Tensor, s: torch.Tensor, text: list) -> torch.Tensor:
        """LoRA kapalıyken verdiği cevaba göre hata farkı; eğimsiz."""
        goal = (eps - z).float()
        with torch.no_grad(), torch.autocast("cuda", DTYPE):
            now = (velocity(self.net, z, eps, s, text, DTYPE) - goal).square().mean(dim=(1, 2, 3))
            with self._base():
                return now - (velocity(self.net, z, eps, s, text, DTYPE) - goal).square().mean(dim=(1, 2, 3))

    def _prefer_step(self, b: dict, sigma: torch.Tensor, noise: torch.Tensor, n: int) -> torch.Tensor:
        """Tercih (Diffusion-DPO, akış eşleştirmesiyle): başlangıçtaki hâline göre doğru yazılı görseli daha iyi, yanlış yazılıyı daha kötü açıklasın."""
        t, eps, s = self.cfg.train, noise.cuda(), sigma.cuda()
        good, bad = b["z"].cuda(), worse_of(b).cuda()
        text = encode_text(self.tok, self.enc, b["caption"], self.cfg.data.max_tokens)
        gap = self._gain(bad, eps, s, text) - self._gain(good, eps, s, text)
        c = t.push * pull(gap, t.prefer_tau)
        for z, k in ((good, c), (bad, -c)):
            with torch.autocast("cuda", DTYPE):
                v = velocity(self.net, z, eps, s, text, DTYPE)
            (k * (v - (eps - z).float()).square().mean(dim=(1, 2, 3)) / n).mean().backward()
        return c.mean() / n

    def _prefers(self, n: int = 24) -> dict[str, list[float]]:
        """Eğitimde görmediği istemlerde doğru yazılıyı tercih etme oranı ve farkı (başta ikisi de 0)."""
        out = {"tercih": [], "tercih_fark": []}
        for k in range(n):
            b = collate([self.val_ds.preferred(random.Random(k))])
            eps, s = torch.randn(b["z"].shape, generator=torch.Generator().manual_seed(k)).cuda(), torch.tensor([(0.8, 0.9, 0.95, 0.98)[k % 4]]).cuda()
            text = encode_text(self.tok, self.enc, b["caption"], self.cfg.data.max_tokens)
            gap = (self._gain(worse_of(b).cuda(), eps, s, text) - self._gain(b["z"].cuda(), eps, s, text)).item()
            out["tercih"].append(float(gap > 0))
            out["tercih_fark"].append(gap)
        return out

    def _tell_apart(self, n: int = 40) -> dict[str, list[float]]:
        """Hep aynı harf çiftlerinde doğru tarifi seçme oranı (yazı tura: 0,5) ve iki tarifin hata farkı."""
        if not self.probe:
            rng = random.Random(0)
            self.probe = [self._latent(collate([self.val_ds.letter_pair(rng)])) for _ in range(n)]
        out = {"ayirt": [], "fark": []}
        for k, b in enumerate(self.probe):
            eps = torch.randn(b["z"].shape, generator=torch.Generator().manual_seed(k))
            wrong, right = (self._gap(x, torch.tensor([(0.8, 0.88, 0.94, 0.97)[k % 4]]), eps)[-1].item() for x in (b, {**b, "neg": b["caption"]}))
            out["ayirt"].append(float(wrong > right))
            out["fark"].append(wrong - right)
        return out

    def _probes(self) -> dict[str, list[float]]:
        d = self.cfg.data
        return (self._tell_apart() if d.harf else {}) | (self._prefers() if d.tercih else {}) | (self._understands() if d.kisa else {})

    def _understands(self, n: int = 40) -> dict[str, list[float]]:
        """Eğitimde görmediği kısa Türkçe istek, İngilizcesinin cevabından ne kadar uzak? Küçük olan iyi."""
        out, k = [], self.cfg.data.kisa_size // 8
        for i, r in enumerate(self.val_ds.short[:n]):
            eps = torch.randn(1, 16, k, k, generator=torch.Generator().manual_seed(i))
            out.append(self._path_loss({"caption": [r["tr"]], "ref": [r["en"]]}, eps, (1.0, 0.9, 0.75, 0.6)[i % 4]).item())
        return {"anla": out}

    @torch.no_grad()
    def _letters(self) -> dict[str, float]:
        self.net.eval()
        self.ema.swap()
        try:
            return {k: sum(v) / len(v) for k, v in self._probes().items()}
        finally:
            self.ema.swap()
            self.net.train()

    def _path_loss(self, b: dict, noise: torch.Tensor, end: float, blank: bool = False) -> torch.Tensor:
        """Taban modelin kendi yolunda fark. `blank`: koşulsuz dal; o da tabandaki gibi kalmalı."""
        n = self.cfg.data.max_tokens
        cap, ref, empty = encode_text(self.tok, self.enc, [b["caption"][0], b["ref"][0], ""], n)
        with torch.autocast("cuda", DTYPE):
            x, sigma = rollout(self.net, self._base, noise.cuda(), [ref], [empty], end, self.shift, DTYPE)
            return match_loss(self.net, self._base, x, sigma, [empty if blank else cap], [empty if blank else ref], DTYPE)

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Aynı örnek, aynı gürültü, aynı σ: ölçümler adımlar arasında karşılaştırılabilir. EMA ağırlıklarıyla."""
        self.net.eval()
        self.ema.swap()
        per: dict[str, list[float]] = defaultdict(list)
        text, drift, gaps = [], [], []
        n = min(self.cfg.train.val_samples, len(self.val_ds))
        order = torch.randperm(len(self.val_ds), generator=torch.Generator().manual_seed(0))[:n].tolist()
        try:
            for k, i in enumerate(order):
                b = collate([self.val_ds[(i, 0)]])
                g = torch.Generator().manual_seed(i)
                sigma = shift_sigma(torch.tensor([(k % 8 + 0.5) / 8]), self.shift)
                eps = torch.randn(b["z"].shape, generator=g)
                per[b["source"][0]].append(self._loss(b, sigma, eps, check=1).item())
                if b["mask"][0] is not None:  # yalnız harflerin olduğu yer
                    text.append(self._loss(b, sigma, eps, check=ONLY_TEXT).item())
                if b["ref"][0] and len(drift) < max(8, n // 8):  # İngilizce tarifte taban modelin kendi yolundan ne kadar uzaklaştık
                    drift.append(self._path_loss({**b, "caption": b["ref"]}, eps, (1.0, 0.85, 0.7, 0.5)[len(drift) % 4]).item())
            gaps = self._probes().items()
        finally:
            self.ema.swap()
            self.net.train()
        every = [x for v in per.values() for x in v]
        out = {"val": sum(every) / len(every), **{f"val_{s}": sum(v) / len(v) for s, v in sorted(per.items())}}
        return out | {k: sum(v) / len(v) for k, v in (("harf", text), ("kayma", drift), *gaps) if v}

    def run(self) -> None:
        t = self.cfg.train
        for k in STOP:
            signal.signal(k, self._on_signal)
        self.resume()
        fresh = self.step  # iyileştirici sıfırdan başlıyorsa ilk adımlar küçük olsun: sonradan katılan kart ortak ağırlığı sarsmasın
        if self.peer:
            self._log(**self.peer.join())
        sampler = BucketSampler(self.train_ds, 1, t.steps * t.batch_size, t.seed + zlib.crc32(t.share.encode()), self.step * t.batch_size)
        loader = iter(DataLoader(self.train_ds, batch_sampler=sampler, num_workers=self.cfg.data.num_workers, collate_fn=collate,
                                 worker_init_fn=deaf, pin_memory=True, persistent_workers=self.cfg.data.num_workers > 0))
        n_par = sum(p.numel() for p in self.params) / 1e6
        self._log(train=len(self.train_ds), val=len(self.val_ds), lora_m=round(n_par, 1), shift=self.shift)
        if self.step == 0:
            self._log(**self.validate())  # başlangıç: LoRA etkisizken taban model
        elif self.cfg.data.harf or self.cfg.data.tercih:
            self._log(**self._letters())
        self.net.train()
        run, t0 = 0.0, time.time()
        while (at := self.peer.position if self.peer else self.step) < t.steps:
            for g in self.opt.param_groups:
                g["lr"] = t.lr * lr_at(at, t.steps, t.warmup) * (min(1.0, (self.step - fresh + 1) / 30) if self.peer else 1.0)
            total = 0.0
            for u in sample_u(t.batch_size).split(1):
                b = self._latent(next(loader))
                src = b["source"][0]
                shift = t.distill_shift if t.distill_shift and src in t.distill else self.shift
                detail = src in t.detail and torch.rand(()) < t.detail_share
                sigma = to_sigma(u, t.detail_shift, "logit_normal") if detail else to_sigma(u, shift, t.timestep_sampling)
                noise = torch.randn_like(b["z"])
                if b["worse"][0] is not None:
                    total += self._prefer_step(b, shift_sigma(PAIR_U[0] + (1 - PAIR_U[0]) * u, self.shift), noise, t.batch_size)
                    continue
                if src == "kisa":  # ne çizileceği yolun başında belli olur: u 0,55-1
                    loss = t.distill_weight * self._path_loss(b, noise, 1 - 0.45 * torch.rand(()).item()).mean() / t.batch_size
                    loss.backward()
                    total += loss.detach()
                    continue
                if b["neg"][0]:
                    sigma = shift_sigma(PAIR_U[0] + (PAIR_U[1] - PAIR_U[0]) * u, self.shift)
                    total += self._pair_step(b, sigma, noise, t.batch_size)
                    continue
                if t.rollout and b["ref"][0] and src not in SYNTHETIC and torch.rand(()) < t.rollout:
                    loss = t.distill_weight * self._path_loss(b, noise, 0.35 + 0.65 * torch.rand(()).item(), blank=torch.rand(()) < 0.15)
                else:
                    loss = self._loss(b, sigma, noise)
                loss = loss.mean() / t.batch_size
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(self.params, t.max_grad_norm)
            if not torch.isfinite(norm):
                self.opt.zero_grad(set_to_none=True)
                self.step += 1
                self._log(uyari="sonsuz gradyan, adım atlandı")
                continue
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.ema.update()
            self.step += 1
            run += float(total)
            if self.peer:
                self.peer.n += 1
                if self.peer.n % t.share_every == 0 or self.peer.position >= t.steps or self.stop:
                    t1 = time.time()
                    self._log(**self.peer.sync())
                    t0 += time.time() - t1  # hız ölçüsüne eşitleme beklemesi girmesin
            if self.step % t.log_every == 0:
                dt = time.time() - t0
                self._log(loss=run / t.log_every, grad=float(norm), lr=self.opt.param_groups[0]["lr"],
                          img_s=t.log_every * t.batch_size / dt, vram_gb=torch.cuda.max_memory_allocated() / 1e9)
                run, t0 = 0.0, time.time()
            if (self.cfg.data.harf or self.cfg.data.tercih or self.cfg.data.kisa) and self.step % 100 == 0 and self.step % t.val_every:
                self._log(**self._letters())
            if self.step % t.val_every == 0:
                v = self.validate()
                self._log(**v)
                if v["val"] < self.best - 1e-5:
                    self.best, self.bad = v["val"], 0
                    self._save("best")
                else:
                    self.bad += 1
                    if self.bad >= t.patience:
                        self._log(durdu="doğrulama kaybı iyileşmiyor (overfitting)")
                        break
                t0 = time.time()
            if self.step % t.save_every == 0 or self.stop:
                self._save(f"step-{self.step}")
                t0 = time.time()
            if self.stop:
                self._log(durdu=f"{self.stop} geldi, kaydedildi; aynı komut kaldığı yerden sürer")
                raise SystemExit(3)
        self._save("last")


def train(cfg: Config) -> None:
    try:
        Trainer(cfg).run()
    finally:
        reap()
