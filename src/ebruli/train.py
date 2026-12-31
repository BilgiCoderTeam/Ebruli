"""Z-Image LoRA eğitimi; tek 48 GB GPU (L40S) için.

Görseller GPU'dan tek tek geçer, gradyan adım boyunca birikir. Yığın halinde geçerlerse açıklamalar farklı uzunlukta olduğu
için dikkat maskesi gerekir, maske de flash attention'ı kapatır: 1024 px'te derlemeyle birlikte 0,32 yerine 0,99 görsel/sn (DEVLOG, 26 Aralık 2026).
Bellek: transformer bf16 ~12,3 GB + metin kodlayıcı ~8 GB sabit; kalanı etkinleştirmelere kalır. VAE eğitimde yüklenmez.
Metin GPU'da anında kodlanır: her adımda farklı açıklama kullanılabilir, diskte yüzlerce GB gömme tutulmaz.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data.dataset import BucketSampler, LatentDataset, collate
from .flow import flow_loss, sample_sigma, shift_sigma
from .model import DTYPE, TextEmbedCache, encode_text, load_text, load_transformer, scheduler_shift


def lr_at(step: int, total: int, warmup: int, min_lr_ratio: float = 0.05) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    p = (step - max(0, warmup)) / max(1, total - max(0, warmup))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, p))))


def prune_checkpoints(out: Path, keep: int) -> list[Path]:
    steps = sorted(out.glob("step-*"), key=lambda p: int(p.name[5:]))
    if keep <= 0:
        old = steps
    elif len(steps) > keep:
        old = steps[:-keep]
    else:
        old = []
    for p in old:
        shutil.rmtree(p, ignore_errors=True)
    return old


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


class Ema:
    def __init__(self, params: list[torch.nn.Parameter], decay: float):
        self.params, self.decay, self.n = params, decay, 0
        self.shadow = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self) -> None:
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(self.shadow, [p.detach() for p in self.params], 1.0 - d)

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
        torch.manual_seed(cfg.train.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = cfg.train.cudnn_benchmark
        torch.set_float32_matmul_precision("high")
        self.cfg, t = cfg, cfg.train
        self.text_cache = TextEmbedCache(t.text_cache_size) if t.text_cache_size > 0 else None
        self.stop = ""
        self.skipped_steps = 0
        self.consecutive_nonfinite = 0
        self.out = Path(t.output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.train_ds, self.val_ds = LatentDataset(cfg, "train"), LatentDataset(cfg, "val")
        self.shift = t.shift or scheduler_shift(cfg.model)
        self.tok, self.enc = load_text(cfg.model)
        self.net = load_transformer(cfg.model)
        lo = cfg.lora
        self.net.add_adapter(LoraConfig(r=lo.rank, lora_alpha=lo.alpha, lora_dropout=lo.dropout, target_modules=lo.targets, init_lora_weights="gaussian"))
        self.params = [p for p in self.net.parameters() if p.requires_grad]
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
        self.step, self.best, self.bad = 0, math.inf, 0
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")

    # --- kayıt ---
    def _load_lora(self, path: str) -> None:
        from diffusers import ZImagePipeline
        from peft import set_peft_model_state_dict

        sd = {k.removeprefix("transformer."): v for k, v in ZImagePipeline.lora_state_dict(path).items()}
        r = set_peft_model_state_dict(self.net, sd)
        if r.unexpected_keys or any("lora_" in k for k in r.missing_keys):
            raise RuntimeError(f"{path} bu LoRA ayarıyla uyuşmuyor")

    def _save(self, name: str) -> Path:
        from diffusers import ZImagePipeline
        from peft.utils import get_peft_model_state_dict

        if not all(torch.isfinite(x).all() for x in (*self.params, *self.ema.shadow)):
            self._log(uyari=f"{name} kaydedilmedi: ağırlıkta sonlu olmayan değer var")
            if name == "last":
                raise RuntimeError("ağırlıkta sonlu olmayan değer var")
            return self.out / name
        d, tmp = self.out / name, self.out / f".{name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        self.ema.swap()
        try:
            ZImagePipeline.save_lora_weights(str(tmp), transformer_lora_layers=get_peft_model_state_dict(self.net))
        finally:
            self.ema.swap()
        if name.startswith("step-"):
            state_path = tmp / "state.pt"
            torch.save({"step": self.step, "best": self.best, "bad": self.bad, "params": [p.detach().cpu() for p in self.params],
                        "ema": [s.cpu() for s in self.ema.shadow], "ema_n": self.ema.n, "opt": self.opt.state_dict()}, state_path)
            with open(state_path, "rb") as f:
                os.fsync(f.fileno())
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        prune_checkpoints(self.out, self.cfg.train.keep_checkpoints)
        return d

    def resume(self) -> None:
        found = sorted(self.out.glob("step-*/state.pt"), key=lambda p: int(p.parent.name[5:]))
        if not found:
            return
        s = torch.load(found[-1], map_location="cpu", weights_only=True)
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

    def _on_signal(self, num: int, _frame) -> None:
        self.stop = signal.Signals(num).name
        signal.signal(num, signal.SIG_DFL)

    def _loss(self, b: dict, sigma: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        text = encode_text(self.tok, self.enc, b["caption"], self.cfg.data.max_tokens, cache=self.text_cache)
        z = b["z"].cuda(non_blocking=True).float()
        noise_gpu = noise.cuda(non_blocking=True).float()
        sigma_gpu = sigma.cuda(non_blocking=True)
        with torch.autocast("cuda", DTYPE):
            return flow_loss(self.net, z, noise_gpu, sigma_gpu, text, DTYPE)

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Aynı örnek, aynı gürültü, aynı σ: ölçümler adımlar arasında karşılaştırılabilir. EMA ağırlıklarıyla."""
        self.net.eval()
        self.ema.swap()
        per: dict[str, list[float]] = defaultdict(list)
        n = min(self.cfg.train.val_samples, len(self.val_ds))
        order = torch.randperm(len(self.val_ds), generator=torch.Generator().manual_seed(0))[:n].tolist()
        try:
            for k, i in enumerate(order):
                b = collate([self.val_ds[(i, 0)]])
                g = torch.Generator().manual_seed(i)
                sigma = shift_sigma(torch.tensor([(k % 8 + 0.5) / 8]), self.shift)
                per[b["source"][0]].append(self._loss(b, sigma, torch.randn(b["z"].shape, generator=g)).item())
        finally:
            self.ema.swap()
            self.net.train()
        every = [x for v in per.values() for x in v]
        return {"val": sum(every) / len(every), **{f"val_{s}": sum(v) / len(v) for s, v in sorted(per.items())}}

    def run(self) -> None:
        t = self.cfg.train
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, self._on_signal)
        self.resume()
        sampler = BucketSampler(self.train_ds, 1, t.steps * t.batch_size, t.seed, self.step * t.batch_size)
        dl_kw = {"batch_sampler": sampler, "num_workers": self.cfg.data.num_workers, "collate_fn": collate,
                 "pin_memory": True, "persistent_workers": self.cfg.data.num_workers > 0}
        if self.cfg.data.num_workers > 0:
            dl_kw["prefetch_factor"] = self.cfg.data.prefetch_factor
        loader = iter(DataLoader(self.train_ds, **dl_kw))
        n_par = sum(p.numel() for p in self.params) / 1e6
        self._log(train=len(self.train_ds), val=len(self.val_ds), lora_m=round(n_par, 1), shift=self.shift)
        if self.step == 0:
            self._log(**self.validate())  # başlangıç: LoRA etkisizken taban model
        self.net.train()
        run, ema_loss, t0 = 0.0, None, time.time()
        while self.step < t.steps:
            for g in self.opt.param_groups:
                g["lr"] = t.lr * lr_at(self.step, t.steps, t.warmup, t.min_lr_ratio)
            total = 0.0
            for sigma in sample_sigma(t.batch_size, self.shift, t.timestep_sampling).split(1):
                b = next(loader)
                noise = torch.randn(b["z"].shape, dtype=torch.float32)
                loss = self._loss(b, sigma, noise).mean() / t.batch_size
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(self.params, t.max_grad_norm)
            if not torch.isfinite(norm):
                self.opt.zero_grad(set_to_none=True)
                self.step += 1
                self.skipped_steps += 1
                self.consecutive_nonfinite += 1
                self._log(uyari="sonsuz gradyan, adım atlandı", skipped=self.skipped_steps, consecutive=self.consecutive_nonfinite)
                if self.consecutive_nonfinite >= t.max_consecutive_nonfinite:
                    raise RuntimeError(f"üst üste {self.consecutive_nonfinite} sonlu olmayan gradyan; eğitim durduruldu")
                continue
            self.consecutive_nonfinite = 0
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.ema.update()
            self.step += 1
            step_loss = float(total)
            run += step_loss
            ema_loss = step_loss if ema_loss is None else t.ema_loss_decay * ema_loss + (1.0 - t.ema_loss_decay) * step_loss
            if self.step % t.log_every == 0:
                dt = max(1e-6, time.time() - t0)
                extra = {"cache_hits": self.text_cache.hits} if self.text_cache is not None else {}
                self._log(loss=run / t.log_every, loss_ema=ema_loss, grad=float(norm), lr=self.opt.param_groups[0]["lr"],
                          img_s=t.log_every * t.batch_size / dt, vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                          skipped=self.skipped_steps, **extra)
                run, t0 = 0.0, time.time()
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
                self._log(durdu=f"{self.stop} sinyali alındı, kaydedilip çıkılıyor")
                return
        self._save("last")


def train(cfg: Config) -> None:
    Trainer(cfg).run()
