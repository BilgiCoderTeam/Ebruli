"""Z-Image parçalarını yükleme ve metin kodlama."""

from __future__ import annotations

from pathlib import Path

import torch

from .config import ModelCfg

DTYPE = torch.bfloat16


def load_vae(m: ModelCfg, device: str = "cuda"):
    from diffusers import AutoencoderKL

    # config'te force_upcast var: bf16'da renk kayması olmasın
    return AutoencoderKL.from_pretrained(m.id, revision=m.revision, subfolder="vae", torch_dtype=torch.float32).to(device).eval().requires_grad_(False)


def load_text(m: ModelCfg, device: str = "cuda"):
    from transformers import AutoTokenizer, Qwen3Model

    tok = AutoTokenizer.from_pretrained(m.id, revision=m.revision, subfolder="tokenizer")
    enc = Qwen3Model.from_pretrained(m.id, revision=m.revision, subfolder="text_encoder", torch_dtype=DTYPE)
    # Boru hattı hidden_states[-2] kullanır: son katman hiç işe yaramaz
    enc.layers = enc.layers[:-1]
    enc.norm = torch.nn.Identity()
    return tok, enc.to(device).eval().requires_grad_(False)


def load_transformer(m: ModelCfg, device: str = "cuda"):
    from diffusers import ZImageTransformer2DModel

    t = ZImageTransformer2DModel.from_pretrained(m.id, revision=m.revision, subfolder="transformer", torch_dtype=DTYPE)
    return t.to(device).requires_grad_(False)


LORA = "pytorch_lora_weights.safetensors"


def fuse(net, path: str) -> None:
    """LoRA'yı ağırlıklara eritir. Sonradan eklenen LoRA kapatılınca geriye bu model kalır."""
    net.load_lora_adapter(path, weight_name=LORA)
    net.fuse_lora(safe_fusing=True)
    net.unload_lora()


def join(parts: list[str], out: str) -> None:
    """Üst üste eğitilmiş LoRA'ları tek dosyada toplar: rank'lar eklenir, sonuç matematikçe aynıdır (hepsinde alpha = rank)."""
    from safetensors.torch import load_file, save_file

    sds = [load_file(Path(p) / LORA) for p in parts]
    if any(k.endswith("alpha") for sd in sds for k in sd) or len({frozenset(sd) for sd in sds}) != 1:
        raise ValueError("LoRA'lar aynı katmanlarda ve alpha = rank olmalı")
    Path(out).mkdir(parents=True, exist_ok=True)
    save_file({k: torch.cat([sd[k] for sd in sds], dim=0 if ".lora_A." in k else 1).contiguous() for k in sds[0]}, Path(out) / LORA)


def scheduler_shift(m: ModelCfg) -> float:
    from diffusers import FlowMatchEulerDiscreteScheduler

    return float(FlowMatchEulerDiscreteScheduler.load_config(m.id, revision=m.revision, subfolder="scheduler")["shift"])


@torch.no_grad()
def encode_text(tok, enc, prompts: list[str], max_tokens: int) -> list[torch.Tensor]:
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=True) for p in prompts]
    b = tok(chats, padding=True, truncation=True, max_length=max_tokens, padding_side="right", return_tensors="pt").to(enc.device)
    mask = b.attention_mask.bool()
    h = enc(input_ids=b.input_ids, attention_mask=mask, use_cache=False).last_hidden_state
    return [h[i][mask[i]] for i in range(len(prompts))]


@torch.no_grad()
def encode_image(vae, pixels: torch.Tensor) -> torch.Tensor:
    z = vae.encode(pixels.to(vae.device, vae.dtype)).latent_dist.mode()
    return (z - vae.config.shift_factor) * vae.config.scaling_factor
