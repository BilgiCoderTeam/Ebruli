"""Bilge-9B-base üzerine istem LoRA'sı (QLoRA, 4 bit). Tek 16 GB T4 için yazıldı; daha büyük kartta da çalışır.

    python -m ebruli.prompt.train --pairs data/istem_ciftleri.jsonl --out outputs/istem --probe   # 20 adım: bellek ve hız
    python -m ebruli.prompt.train --pairs data/istem_ciftleri.jsonl --out outputs/istem           # tam eğitim; kesilirse sürer

T4'te yerleşik bf16 yok: fp16 + GradScaler. Taşmaya karşı LoRA, normlar ve katmanlar arası akış fp32'dir. Devin'in kutusu uyuyup
uyanabildiği için durum birkaç dakikada bir yazılır; aynı komut kaldığı yerden sürer.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

HEAD = "Türkçe: {}\nİngilizce:"  # base model: sohbet şablonu yok, biçim sabit


@dataclass
class PromptCfg:
    model: str = "BILGEM-AI/Bilge-9B-base"
    revision: str = "e7579703dd60b6ad3b97630560cc4840f7ba755b"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 1e-4
    epochs: int = 3
    batch: int = 4
    accum: int = 4
    max_len: int = 384
    eval_every: int = 60  # optimizer adımı
    save_min: float = 4  # dakika
    patience: int = 3
    seed: int = 42


def head_ids(tok, short: str) -> list[int]:
    ids = list(tok(HEAD.format(short)).input_ids)
    return ids[:-1] if ids and ids[-1] == tok.eos_token_id else ids


def encode(tok, short: str, long: str) -> tuple[list[int], list[int]]:
    """Kayıp yalnız ayrıntılı kısımdan: model kısa istemi üretmeyi değil, ondan yola çıkmayı öğrenir."""
    head = head_ids(tok, short)
    body = list(tok(" " + long, add_special_tokens=False).input_ids) + [tok.eos_token_id]
    return head + body, [-100] * len(head) + body


def collate(items: list[tuple[list[int], list[int]]], pad: int, device) -> dict[str, torch.Tensor]:
    n = max(len(i) for i, _ in items)
    ids = torch.tensor([i + [pad] * (n - len(i)) for i, _ in items], device=device)
    labels = torch.tensor([y + [-100] * (n - len(y)) for _, y in items], device=device)
    mask = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in items], device=device)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def read_pairs(path: str | Path) -> tuple[list[dict], list[dict]]:
    """Süzgeçten kalanlar (`red`) dışarıda. Birden çok dosya aynı kimliği taşıyorsa ilki geçerlidir."""
    rows: dict[str, dict] = {}
    for p in str(path).split(","):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else {}
            if r and not r.get("red"):
                rows.setdefault(r["id"], r)
    return [r for r in rows.values() if r["split"] == "train"], [r for r in rows.values() if r["split"] == "val"]


def load_base(c: PromptCfg):
    """4 bit taban model. Eğitim ve kullanım aynı yoldan yükler; ikisi de `autocast(dtype)` içinde çağrılmalı."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    native = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if native else torch.float16
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    kw = {} if Path(c.model).is_dir() else {"revision": c.revision}
    tok = AutoTokenizer.from_pretrained(c.model, **kw)
    model = AutoModelForCausalLM.from_pretrained(c.model, device_map={"": 0}, dtype=dtype, quantization_config=q, **kw)
    # peft'in hazır işlevi gömme ve çıkış katmanını da fp32'ye çevirip 16 GB'lık kartta ~2,5 GB harcar; normlar yeterli
    for p in model.parameters():
        p.requires_grad = False
        if p.ndim == 1 and p.is_floating_point():
            p.data = p.data.float()
    model.get_input_embeddings().register_forward_hook(lambda _m, _i, out: out.float())  # artık akış fp32 toplanır
    return tok, model, dtype


def load_model(c: PromptCfg):
    from peft import LoraConfig, get_peft_model

    tok, model, dtype = load_base(c)
    model.config.use_cache = False
    model.activation_checkpointing_enable({"use_reentrant": False})
    return tok, get_peft_model(model, lora_config(c, LoraConfig)), dtype


def lora_config(c: PromptCfg, cls):
    return cls(
        r=c.rank,
        lora_alpha=c.alpha,
        lora_dropout=c.dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )


class Fitter:
    def __init__(self, model, tok, train: list[dict], val: list[dict], c: PromptCfg, out: Path, dtype=None, device="cuda"):
        self.model, self.tok, self.c, self.out, self.dtype, self.device = model, tok, c, Path(out), dtype, device
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        # Sığmayan örnek kesilmez, atılır: kesik örnek modele "bitirmeden dur" demeyi öğretir
        self.train = [e for r in train if len((e := encode(tok, r["kisa"], r["uzun"]))[0]) <= c.max_len]
        self.val = [e for r in val if len((e := encode(tok, r["kisa"], r["uzun"]))[0]) <= c.max_len]
        if not self.train or not self.val:
            raise RuntimeError("eğitim ya da doğrulama verisi boş")
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=c.lr, weight_decay=0.01)
        self.scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        self.per_epoch = max(1, len(self.train) // (c.batch * c.accum))
        self.total = self.per_epoch * c.epochs
        self.step, self.best, self.bad, self.saved = 0, math.inf, 0, time.time()
        self.out.mkdir(parents=True, exist_ok=True)

    def _loss(self, items) -> torch.Tensor:
        with torch.autocast("cuda", self.dtype or torch.float32, enabled=self.dtype is not None):
            return self.model(**collate(items, self.pad, self.device)).loss

    def _batch(self, step: int, k: int) -> list:
        """Adım numarasından türer: kesilip sürdürülünce aynı sıra devam eder."""
        epoch, i = divmod(step, self.per_epoch)
        order = list(range(len(self.train)))
        random.Random(f"{self.c.seed}-{epoch}").shuffle(order)
        a = (i * self.c.accum + k) * self.c.batch
        return [self.train[j] for j in order[a : a + self.c.batch]]

    def _log(self, **kw) -> None:
        with open(self.out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": self.step, **kw}, ensure_ascii=False) + "\n")
        print(f"[{self.step}/{self.total}]", " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total = count = 0.0
        for i in range(0, len(self.val), self.c.batch):
            part = self.val[i : i + self.c.batch]
            n = sum(sum(y != -100 for y in ys) for _, ys in part)
            total += self._loss(part).item() * n
            count += n
        self.model.train()
        return total / count

    def _save(self) -> None:
        from peft import get_peft_model_state_dict

        s = {"step": self.step, "best": self.best, "bad": self.bad, "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict()}
        s["lora"] = {k: v.cpu() for k, v in get_peft_model_state_dict(self.model).items()}
        torch.save(s, self.out / "state.tmp")
        (self.out / "state.tmp").rename(self.out / "state.pt")
        self.saved = time.time()

    def resume(self) -> None:
        from peft import set_peft_model_state_dict

        if not (self.out / "state.pt").exists():
            return
        s = torch.load(self.out / "state.pt", map_location="cpu", weights_only=True)
        set_peft_model_state_dict(self.model, s["lora"])
        self.opt.load_state_dict(s["opt"])
        self.scaler.load_state_dict(s["scaler"])
        self.step, self.best, self.bad = s["step"], s["best"], s["bad"]
        print(f"{self.step}. adımdan sürüyor", flush=True)

    def _update(self) -> float:
        warm = max(1, self.total // 20)
        lr = self.c.lr * min((self.step + 1) / warm, max(0.05, 0.5 * (1 + math.cos(math.pi * self.step / self.total))))
        for g in self.opt.param_groups:
            g["lr"] = lr
        loss = 0.0
        for k in range(self.c.accum):
            part = self._loss(self._batch(self.step, k)) / self.c.accum
            self.scaler.scale(part).backward()
            loss += part.item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"{self.step}. adımda kayıp {loss}: fp16 taşması; son kayıttan sürdürün ya da bf16'lı kart kullanın")
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        return loss

    def probe(self, steps: int = 20) -> None:
        """Kayıt yazmaz. Önce en uzun örneklerle bir adım (tepe bellek), sonra karışık örneklerle hız."""
        rows, self.train = self.train, sorted(self.train, key=lambda e: -len(e[0]))[: self.c.batch * self.c.accum]
        self.model.train()
        per, self.per_epoch = self.per_epoch, 1
        self._update()
        self.train, self.per_epoch = rows, per
        t0 = time.time()
        loss = [self._update() for _ in range(steps)]
        s = (time.time() - t0) / steps
        peak = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"adım {s:.1f} sn, tepe bellek {peak:.1f} GB, kayıp {loss[0]:.2f} → {loss[-1]:.2f}, ölçek {self.scaler.get_scale():.0f}")
        print(f"tam eğitim en çok {self.total * s / 3600:.1f} saat ({self.total} adım, {len(rows)} çift)", flush=True)

    def run(self) -> None:
        self.resume()
        self._log(train=len(self.train), val=len(self.val))
        if self.step == 0:
            self._log(val_loss=self.validate())
        self.model.train()
        run, t0 = 0.0, time.time()
        while self.step < self.total and self.bad < self.c.patience:
            run += self._update()
            if self.step % 10 == 0:
                self._log(loss=run / 10, sn=(time.time() - t0) / 10)
                run, t0 = 0.0, time.time()
            if self.step % self.c.eval_every == 0 or self.step == self.total:
                v = self.validate()
                self._log(val_loss=v)
                if v < self.best - 1e-4:
                    self.best, self.bad = v, 0
                    self.model.save_pretrained(self.out / "best")
                else:
                    self.bad += 1
                self._save()
                t0 = time.time()
            elif time.time() - self.saved > self.c.save_min * 60:
                self._save()
        self._log(bitti="erken durdu" if self.bad >= self.c.patience else "tamam", en_iyi=self.best)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Bilge-9B-base istem LoRA'sı")
    p.add_argument("--pairs", required=True, help="JSONL; virgülle birden çok dosya")
    p.add_argument("--out", type=Path, default=Path("outputs/istem"))
    p.add_argument("--probe", action="store_true", help="20 adımla bellek ve hız ölç")
    for k, v in asdict(PromptCfg()).items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = vars(p.parse_args(argv))
    pairs, out, probe = a.pop("pairs"), a.pop("out"), a.pop("probe")
    c = PromptCfg(**a)
    torch.manual_seed(c.seed)
    train, val = read_pairs(pairs)
    tok, model, dtype = load_model(c)
    f = Fitter(model, tok, train, val, c, out, dtype)
    if probe:
        f.probe()
        return
    (out / "config.json").write_text(json.dumps(asdict(c), indent=2, ensure_ascii=False), encoding="utf-8")
    f.run()


if __name__ == "__main__":
    main()
