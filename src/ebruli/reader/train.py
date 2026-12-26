"""PaddleOCR-VL üzerine Türkçe harf LoRA'sı. Tek 16 GB T4 için; kutu kapanırsa aynı komut kaldığı yerden sürer.

    python -m ebruli.reader.train --out outputs/okuyucu --steps 3000
    python -m ebruli.reader.train --out outputs/okuyucu --hakem data/dotting   # insan etiketli görsellerle sınav
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset

from ..eval_text import fold, score
from .data import sample, texture_files

MODEL, REV = "PaddlePaddle/PaddleOCR-VL-1.8", "7ce6ff8e4aac449e61f6086641912161b09216ae"  # Apache 2.0, 0,8 milyar parametre
TARGETS = r".*(self_attn\.(q_proj|k_proj|v_proj|o_proj|out_proj)|mlp\.(gate_proj|up_proj|down_proj|fc1|fc2)|projector\.linear_[12])"
SIDE = 640


def small(im: Image.Image, side: int = SIDE) -> Image.Image:
    im = im.convert("RGB")
    im.thumbnail((side, side), Image.Resampling.LANCZOS)
    return im


class Encoder:
    """Görsel (ve varsa yazı) → model girdisi. Kayıp yalnız yazıdan."""

    def __init__(self, path: str = MODEL):
        from transformers import AutoProcessor

        self.p = AutoProcessor.from_pretrained(path, **({} if Path(path).is_dir() else {"revision": REV}))

    def __call__(self, im: Image.Image, text: str | None = None) -> dict:
        msg = [{"role": "user", "content": [{"type": "image", "image": small(im)}, {"type": "text", "text": "OCR:"}]}]
        x = self.p.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        ids = x["input_ids"][0].tolist()
        body = [] if text is None else self.p.tokenizer(text, add_special_tokens=False).input_ids + [self.p.tokenizer.eos_token_id]
        return {"ids": ids + body, "labels": [-100] * len(ids) + body, "types": x["mm_token_type_ids"][0].tolist() + [0] * len(body),
                "pixels": x["pixel_values"], "grid": x["image_grid_thw"], "text": text or ""}

    def collate(self, rows: list[dict], left: bool = False) -> dict:
        n = max(len(r["ids"]) for r in rows)

        def pad(key, v):
            return torch.tensor([[v] * (n - len(r[key])) + r[key] if left else r[key] + [v] * (n - len(r[key])) for r in rows])

        mask = [[0] * (n - len(r["ids"])) + [1] * len(r["ids"]) if left else [1] * len(r["ids"]) + [0] * (n - len(r["ids"])) for r in rows]
        return {"input_ids": pad("ids", self.p.tokenizer.pad_token_id or 0), "labels": pad("labels", -100), "mm_token_type_ids": pad("types", 0),
                "attention_mask": torch.tensor(mask), "pixel_values": torch.cat([r["pixels"] for r in rows]),
                "image_grid_thw": torch.cat([r["grid"] for r in rows]), "texts": [r["text"] for r in rows]}


class Synthetic(IterableDataset):
    def __init__(self, enc: Encoder, seed: int, scenes: list[tuple[str, str]], share: float = 0.2):
        self.enc, self.seed, self.scenes, self.share, self.tex = enc, seed, scenes, share, texture_files()

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = random.Random(f"{self.seed}-{w.id if w else 0}")
        while True:
            if self.scenes and rng.random() < self.share:  # Blender sahneleri: ışık ve malzeme gerçek
                p, t = rng.choice(self.scenes)
                im = Image.open(p)
            else:
                im, t = sample(rng, self.tex)
            yield self.enc(im, t)


def scenes(root: str | Path = "data/sahne_uretim") -> tuple[list, list]:
    """(eğitim, sınav): aynı yazı iki tarafa düşmez."""
    from ..data.manifest import split_of

    out: tuple[list, list] = ([], [])
    for f in sorted(Path(root).glob("kayit-*.jsonl")):
        for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if "hata" not in r and (p := Path(root) / f"{r['id']}.webp").exists():
                out[split_of(f"okuyucu:{fold(r['yazi'])}") == "val"].append((str(p), r["yazi"]))
    return out


def load(path: str = MODEL, lora: str | None = None, train: bool = False):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText

    native = torch.cuda.is_bf16_supported(including_emulation=False)
    kw = {} if Path(path).is_dir() else {"revision": REV}
    m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa", **kw).to("cuda")
    m.config.use_cache = not train
    if train:
        m.requires_grad_(False)
        m.activation_checkpointing_enable({"use_reentrant": False})  # olmadan 2 görsel bile 16 GB'a sığmıyor
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS))
    elif lora:
        m = PeftModel.from_pretrained(m, lora).merge_and_unload()
    return m, torch.bfloat16 if native else torch.float16


@torch.inference_mode()
def read(model, enc: Encoder, dtype, images: list, batch: int = 8) -> list[str]:
    """`images`: yol ya da PIL. Yazıyı satırları boşlukla birleştirerek döndürür."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        rows = [enc(im if isinstance(im, Image.Image) else Image.open(im)) for im in images[i : i + batch]]
        x = {k: v.to("cuda") for k, v in enc.collate(rows, left=True).items() if k not in ("labels", "texts")}
        with torch.autocast("cuda", dtype):
            y = model.generate(**x, max_new_tokens=80, do_sample=False, repetition_penalty=1.0, use_cache=True)
        out += [" ".join(t.split()) for t in enc.p.tokenizer.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True)]
    return out


def judge(got: list[str], rows: list[dict]) -> dict:
    """İnsanın "doğru" kararıyla uyum."""
    ok = [fold(t) == fold(r["target_text"]) for t, r in zip(got, rows, strict=True)]
    human = [r["human_label"] == "correct" for r in rows]
    pair = [(h, o) for h, o in zip(human, ok, strict=True)]
    return {"görsel": len(rows), "uyum": round(sum(h == o for h, o in pair) / len(pair), 3), "doğruyu kaçırdı": pair.count((True, False)),
            "yanlışa doğru dedi": pair.count((False, True))}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Türkçe harf okuyucusu")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", type=Path, default=Path("outputs/okuyucu"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--hakem", type=Path, help="yalnız sınav: human_labeled.jsonl ve images klasörü")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    enc = Encoder(a.model)
    if a.hakem:
        m, dtype = load(a.model, str(a.out / "last") if (a.out / "last").exists() else None)
        rows = [r for r in map(json.loads, (a.hakem / "human_labeled.jsonl").read_text(encoding="utf-8").splitlines()) if (a.hakem / r["image"]).exists()]
        rows = rows[: a.limit or None]
        got = read(m, enc, dtype, [a.hakem / r["image"] for r in rows])
        lines = [{"yazi": r["target_text"], "okunan": t, "insan": r["human_label"]} for r, t in zip(rows, got, strict=True)]
        (a.out / "hakem.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        print(json.dumps(judge(got, rows), ensure_ascii=False))
        return
    fit(a, enc)


def fit(a, enc: Encoder) -> None:
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    a.out.mkdir(parents=True, exist_ok=True)
    m, dtype = load(a.model, train=True)
    params = [q for q in m.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    scaler, step, state = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16), 0, a.out / "state.pt"
    if state.exists():
        s = torch.load(state, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(m, s["lora"])
        opt.load_state_dict(s["opt"])
        scaler.load_state_dict(s["scaler"])
        step = s["step"]
        print(f"{step}. adımdan sürüyor", flush=True)
    tr, va = scenes()
    rng = random.Random(0)
    tex = texture_files()
    exam = [sample(rng, tex) for _ in range(96)]
    data = iter(DataLoader(Synthetic(enc, step, tr), batch_size=a.batch, num_workers=a.workers, collate_fn=enc.collate, prefetch_factor=4))

    def log(**kw) -> None:
        with open(a.out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **kw}, ensure_ascii=False) + "\n")
        print(step, kw, flush=True)

    def save() -> None:
        s = {"step": step, "opt": opt.state_dict(), "scaler": scaler.state_dict(), "lora": {k: v.cpu() for k, v in get_peft_model_state_dict(m).items()}}
        torch.save(s, state.with_suffix(".tmp"))
        state.with_suffix(".tmp").rename(state)
        m.save_pretrained(a.out / "last")

    def test() -> None:
        s1 = score([{"yazi": t, "okunan": o} for (_, t), o in zip(exam, read(m, enc, dtype, [im for im, _ in exam]), strict=True)])
        out = {"sentetik_tam": round(s1["tam"], 3), "sentetik_harf": round(s1["harf"], 4)}
        if va:
            s2 = score([{"yazi": t, "okunan": o} for (_, t), o in zip(va[:96], read(m, enc, dtype, [x for x, _ in va[:96]]), strict=True)])
            out |= {"sahne_tam": round(s2["tam"], 3), "sahne_harf": round(s2["harf"], 4), "karışan": s2["karışan"][:4]}
        log(**out)
        m.train()

    if step == 0:
        test()
    m.train()
    saved, t0, run = time.time(), time.time(), 0.0
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = a.lr * min((step + 1) / 100, max(0.05, 0.5 * (1 + math.cos(math.pi * step / a.steps))))
        for _ in range(a.accum):
            x = {k: v.to("cuda") for k, v in next(data).items() if k != "texts"}
            with torch.autocast("cuda", dtype):
                loss = m(**x).loss / a.accum
            scaler.scale(loss).backward()
            run += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0:
            log(loss=round(run / 20, 4), sn=round((time.time() - t0) / 20, 2))
            t0, run = time.time(), 0.0
        if time.time() - saved > 240:
            save()
            saved = time.time()
        if step % 500 == 0 or step == a.steps:
            save()
            test()
            saved = t0 = time.time()
    log(bitti=True)


if __name__ == "__main__":
    main()
