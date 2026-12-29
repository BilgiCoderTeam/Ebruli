"""Ebruli'nin dil parçası: Z-Image'ın kendi metin kodlayıcısı (Qwen3-4B) Türkçe isteği önce kendi içinde İngilizce düşünür. Ek model yok."""

from __future__ import annotations

import torch

from .config import ModelCfg

EMIR = "Turkish image request to English. Keep quoted text exactly.\n\n"
_ASCII = str.maketrans("çğışöüÇĞİŞÖÜâîû", "cgisouCGISOUaiu")


def ascii_tr(t: str) -> str:
    return t.translate(_ASCII)


def soru(tok, istem: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": EMIR + istem}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_dil(m: ModelCfg, lora: str | None):
    from transformers import AutoTokenizer, Qwen3Model

    tok = AutoTokenizer.from_pretrained(m.id, revision=m.revision, subfolder="tokenizer")
    enc = Qwen3Model.from_pretrained(m.id, revision=m.revision, subfolder="text_encoder", torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    if lora:
        from peft import PeftModel

        enc = PeftModel.from_pretrained(enc, lora).merge_and_unload()
    return tok, enc


@torch.no_grad()
def think(tok, enc, istem: str, en_cok: int = 200) -> str:
    """Çıktı başı (lm_head) dosyada yok ama kelime gömmeleriyle aynıdır (tied). Açgözlü seçim: aynı istek hep aynı tarif."""
    head = enc.get_input_embeddings().weight
    ids = tok(soru(tok, istem), add_special_tokens=False, return_tensors="pt").input_ids.to(head.device)
    past, out = None, []
    for _ in range(en_cok):
        r = enc(input_ids=ids, past_key_values=past, use_cache=True)
        past, t = r.past_key_values, int((r.last_hidden_state[0, -1].float() @ head.float().T).argmax())
        if t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        out.append(t)
        ids = torch.tensor([[t]], device=head.device)
    return tok.decode(out).strip()


def guvenli(istem: str, tarif: str) -> str:
    """Tırnaktaki yazı tarifte harfi harfine yoksa tarif reddedilir, kullanıcının istemi aynen kullanılır."""
    from .prompt.pairs import QUOTED

    yazi = [a or b for a, b in QUOTED.findall(istem)]
    if not tarif or not all(f'"{y}"' in tarif for y in yazi):
        return istem
    # Türkçesi de verilince yerellik kalıyor: köy evi Türk evi, çini tabak tabak oluyor. Yazılı istekte verilmez: yazı iki kez çizilir
    return tarif if yazi else f"{tarif.rstrip('.')}. {istem}"


def think_all(m: ModelCfg, lora: str, istemler: list[str]) -> list[str]:
    """Kodlayıcı işini bitirince bellekten çıkar."""
    import gc

    tok, enc = load_dil(m, lora)
    out = [guvenli(p, think(tok, enc, p)) for p in istemler]
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    return out
