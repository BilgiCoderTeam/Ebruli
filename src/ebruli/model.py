"""Z-Image parçalarını yükleme ve metin kodlama."""

from __future__ import annotations

from collections import OrderedDict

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


def scheduler_shift(m: ModelCfg) -> float:
    from diffusers import FlowMatchEulerDiscreteScheduler

    return float(FlowMatchEulerDiscreteScheduler.load_config(m.id, revision=m.revision, subfolder="scheduler")["shift"])


class TextEmbedCache:
    """Sık tekrar eden metinler (özellikle boş istem "") için boyut-sınırlı LRU önbellek."""

    def __init__(self, max_size: int = 256):
        self.max_size = max(0, max_size)
        self._data: OrderedDict[tuple[str, int], torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, int]) -> torch.Tensor | None:
        if self.max_size <= 0 or key not in self._data:
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return self._data[key]

    def put(self, key: tuple[str, int], value: torch.Tensor) -> None:
        if self.max_size <= 0:
            return
        self._data[key] = value.detach()
        self._data.move_to_end(key)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


@torch.no_grad()
def encode_text(tok, enc, prompts: list[str], max_tokens: int, cache: TextEmbedCache | None = None) -> list[torch.Tensor]:
    if not prompts:
        return []
    out: list[torch.Tensor | None] = [None] * len(prompts)
    todo_idx: list[int] = []
    todo_prompts: list[str] = []
    seen_pos: dict[tuple[str, int], list[int]] = {}
    for i, p in enumerate(prompts):
        key = (p, max_tokens)
        cached = cache.get(key) if cache is not None else None
        if cached is not None:
            out[i] = cached
        elif key in seen_pos:
            seen_pos[key].append(i)
        else:
            seen_pos[key] = [i]
            todo_idx.append(i)
            todo_prompts.append(p)
    if todo_prompts:
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True) for p in todo_prompts]
        b = tok(chats, padding=True, truncation=True, max_length=max_tokens, padding_side="right", return_tensors="pt").to(enc.device)
        mask = b.attention_mask.bool()
        h = enc(input_ids=b.input_ids, attention_mask=mask, use_cache=False).last_hidden_state
        for j, p in enumerate(todo_prompts):
            emb = h[j][mask[j]]
            key = (p, max_tokens)
            if cache is not None:
                cache.put(key, emb)
            for pos in seen_pos[key]:
                out[pos] = emb
    return [x for x in out if x is not None]


@torch.no_grad()
def encode_image(vae, pixels: torch.Tensor) -> torch.Tensor:
    z = vae.encode(pixels.to(vae.device, vae.dtype, non_blocking=True)).latent_dist.mode()
    return (z - vae.config.shift_factor) * vae.config.scaling_factor
