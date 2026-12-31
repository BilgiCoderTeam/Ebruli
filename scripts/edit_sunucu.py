"""Ebruli-Edit 1.0.0 canli HTTP test sunucusu (127.0.0.1:19102).
Qwen3-4B ve Z-Image Edit transformer bloklarini bitsandbytes 4-bit NF4 ile dogrudan GPU'da (~6.5 GB VRAM, ~2.5 GB RAM)
tutarak canli Ebruli 2.6.0 sunucusu (~31.8 GB) ile ayni L40S (46 GB) uzerinde hizli ve OOM olmadan calisir.
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import math
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
from PIL import Image
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3Model

from ebruli.config import LoraCfg, ModelCfg
from ebruli.edit import GIRIS, genislet, harfler
from ebruli.flow import predict, shift_sigma
from ebruli.model import DTYPE, encode_image, encode_text, load_transformer, load_vae, scheduler_shift


def _load_text_4bit(m: ModelCfg):
    tok = AutoTokenizer.from_pretrained(m.id, revision=m.revision, subfolder="tokenizer")
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=DTYPE,
    )
    enc = Qwen3Model.from_pretrained(
        m.id,
        revision=m.revision,
        subfolder="text_encoder",
        quantization_config=qcfg,
        device_map={"": 0},
        torch_dtype=DTYPE,
    )
    enc.layers = enc.layers[:-1]
    enc.norm = torch.nn.Identity()
    return tok, enc.eval().requires_grad_(False)


def _fast_gpu_merge(net: torch.nn.Module) -> None:
    for mod in net.modules():
        if hasattr(mod, "merge") and hasattr(mod, "lora_A"):
            mod.to("cuda")
            mod.merge()
            mod.to("cpu")
    torch.cuda.empty_cache()


def _quantize_linear_4bit_to_cuda(module: torch.nn.Module) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear) and child.in_features >= 1024 and child.out_features >= 1024:
            q = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                compute_dtype=DTYPE,
                compress_statistics=True,
                quant_type="nf4",
            )
            q.weight = bnb.nn.Params4bit(
                child.weight.data.to("cpu", DTYPE).contiguous(),
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
            )
            if child.bias is not None:
                q.bias = torch.nn.Parameter(child.bias.data.to(DTYPE).contiguous(), requires_grad=False)
            setattr(module, name, q.to("cuda"))
            del child
            count += 1
        else:
            count += _quantize_linear_4bit_to_cuda(child)
    return count


def _load_edit_net_4bit(m: ModelCfg, temel: list[str], edit_yol: str, rank: int = 64) -> torch.nn.Module:
    net = load_transformer(m, device="cpu")
    for x in temel:
        net.load_lora_adapter(x, weight_name="pytorch_lora_weights.safetensors")
        _fast_gpu_merge(net)
        net.unload_lora()
    genislet(net)
    net.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=LoraCfg().targets, init_lora_weights="gaussian"))
    sd = load_file(Path(edit_yol) / "edit.safetensors", device="cpu")
    net.all_x_embedder[GIRIS].load_state_dict(
        {k.removeprefix("giris."): v.to(DTYPE) for k, v in sd.items() if k.startswith("giris.")}
    )
    res = set_peft_model_state_dict(net, {k: v.to(DTYPE) for k, v in sd.items() if not k.startswith("giris.")})
    if res.unexpected_keys:
        raise RuntimeError(f"Edit uyusmazligi: {res.unexpected_keys[:3]}")
    _fast_gpu_merge(net)
    net.unload_lora()
    del sd
    gc.collect()

    n_q = _quantize_linear_4bit_to_cuda(net)
    # Kalan kucuk bf16 katmanlari (giris 32-kanal, norm, embedder, final) GPU'ya al
    for p in net.parameters():
        if p.device.type != "cuda":
            p.data = p.data.to("cuda", DTYPE)
    for b in net.buffers():
        if b.device.type != "cuda":
            b.data = b.data.to("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    print(f"NF4 quantized {n_q} linear layers -> GPU VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    return net.eval().requires_grad_(False)


class EditMotoru:
    def __init__(self, temel: list[str], edit_yol: str, rank: int = 64):
        m = ModelCfg()
        self.kilit = threading.Lock()
        self.sayi = 0
        self.tok, self.enc = _load_text_4bit(m)
        self.vae = load_vae(m, device="cuda")
        self.shift = scheduler_shift(m)
        self.net = _load_edit_net_4bit(m, temel, edit_yol, rank)
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def duzenle(
        self,
        foto: Image.Image,
        komut: str,
        adim: int = 24,
        cfg: float = 4.0,
        tohum: int = 1,
        guc: float | None = None,
    ) -> Image.Image:
        k = 1024 / math.sqrt(foto.width * foto.height)
        w, h = (max(256, round(s * k / 16) * 16) for s in foto.size)
        px = (
            torch.from_numpy(
                np.asarray(foto.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
            ).permute(2, 0, 1)[None]
            / 127.5
            - 1
        )
        t = re.findall(r'"([^"]+)"', komut)
        yazi_isi = bool(t) and any(k in komut.lower() for k in ("yazı", "yazi", "tabela", "replace", "change the text", "yerine"))
        if guc is None:
            # Yazi degistirmede model tam gurultuden piksel koruyacak sekilde egitildi (1.0);
            # sahne/isik/mevsim/stil degisiminde 0.76 SDEdit ile ana yapinin/nesnenin silueti korunur.
            guc = 1.0 if yazi_isi else 0.76
        guc = max(0.35, min(1.0, float(guc)))
        tam_komut = komut + (harfler(t[-1]) if yazi_isi else "")

        with self.kilit:
            once = encode_image(self.vae, px).float()
            text = [x.to("cuda", DTYPE) for x in encode_text(self.tok, self.enc, [tam_komut], 512)]
            bos = [x.to("cuda", DTYPE) for x in encode_text(self.tok, self.enc, [""], 512)]
            gen = torch.Generator("cuda").manual_seed(int(tohum))
            eps = torch.randn(once.shape, generator=gen, device="cuda")
            s_full = torch.cat([shift_sigma(torch.linspace(1, 1 / adim, adim), self.shift), torch.zeros(1)]).to(eps)
            if guc < 0.99:
                # Flow-matching SDEdit: guc degerinden 0'a dogru adimla
                n_sub = max(12, int(round(adim * guc)))
                s = torch.linspace(guc, 0.0, n_sub + 1, device=eps.device, dtype=eps.dtype)
                x = (1.0 - s[0]) * once + s[0] * eps
            else:
                s = s_full
                x = eps
            with torch.autocast("cuda", DTYPE):
                for i in range(len(s) - 1):
                    y = torch.cat([x, once], 1)
                    v = predict(self.net, y, s[i][None], text, DTYPE)
                    v0 = predict(self.net, y, s[i][None], bos, DTYPE)
                    x = x + (s[i + 1] - s[i]) * (v0 + cfg * (v - v0))
            c = self.vae.config
            o = self.vae.decode(x.float() / c.scaling_factor + c.shift_factor, return_dict=False)[0][0]
            img_np = ((o.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            del once, text, bos, eps, x, o
            torch.cuda.empty_cache()
            self.sayi += 1
            return Image.fromarray(img_np)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--temel", default="outputs/foto-768/g035+outputs/son-1024b/secilen+outputs/t200")
    p.add_argument("--edit", default="outputs/edit-bak/son")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--port", type=int, default=19102)
    a = p.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t0 = time.time()
    motor = EditMotoru([x for x in a.temel.split("+") if x], a.edit, a.rank)
    print(
        f"EDIT SUNUCU HAZIR ({time.time() - t0:.1f} sn, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB) port={a.port}",
        flush=True,
    )

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def cevap(self, kod: int, d: dict) -> None:
            b = json.dumps(d, ensure_ascii=False).encode("utf-8")
            self.send_response(kod)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/durum":
                return self.cevap(200, {"hazir": True, "surum": "edit-1.0.0-nf4", "islenen": motor.sayi})
            self.cevap(404, {"hata": "bulunamadi"})

        def do_POST(self):
            if self.path != "/duzenle":
                return self.cevap(404, {"hata": "bulunamadi"})
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= 20 * 1024 * 1024:
                return self.cevap(400, {"hata": "gecersiz boyut"})
            try:
                q = json.loads(self.rfile.read(n))
                foto_raw = str(q.get("foto") or q.get("foto_b64") or "").strip()
                if "," in foto_raw and foto_raw.startswith("data:"):
                    foto_raw = foto_raw.split(",", 1)[1]
                if not foto_raw:
                    return self.cevap(400, {"hata": "foto eksik"})
                komut = str(q.get("komut") or "").strip()
                if not komut or len(komut) > 1000:
                    return self.cevap(400, {"hata": "komut eksik veya uzun"})
                adim = max(10, min(40, int(q.get("adim") or 24)))
                cfg = max(1.0, min(8.0, float(q.get("cfg") or 4.0)))
                tohum = int(q.get("tohum") or 1) % (2**31 - 1) or 1
                guc_raw = q.get("guc")
                guc = float(guc_raw) if guc_raw is not None else None
                img = Image.open(io.BytesIO(base64.b64decode(foto_raw))).convert("RGB")
                t_start = time.time()
                out = motor.duzenle(img, komut, adim=adim, cfg=cfg, tohum=tohum, guc=guc)
                buf = io.BytesIO()
                out.save(buf, format="JPEG", quality=92)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                self.cevap(200, {
                    "ok": True,
                    "gorsel": f"data:image/jpeg;base64,{b64}",
                    "saniye": round(time.time() - t_start, 2),
                    "surum": "edit-1.0.0",
                })
            except Exception as e:
                self.cevap(500, {"ok": False, "hata": str(e)})

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
