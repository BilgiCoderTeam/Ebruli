"""Türkçe istemi ayrıntılı İngilizce tarife çevirir. Sonuç güvenilir değilse kullanıcının yazdığı istem aynen kullanılır.

    python -m ebruli.prompt.expand --lora outputs/istem/best "van kedisi" '"Hoş geldiniz" yazan tabela'

Neden İngilizce: Z-Image Türkçe tarifin etkisinin yarısından fazlasını kaçırıyor ("van kedisi" → minibüs), aynı şeyi İngilizce
okuyunca doğru çiziyor (DEVLOG, 27 Aralık 2026). Tırnak içindeki yazı görsele yazılacağı için Türkçe kalır.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from pathlib import Path

from .pairs import QUOTED, quotes

ENGLISH = {"a", "an", "the", "of", "with", "in", "on", "and", "is", "are", "at", "from", "by"}
TURKISH = re.compile(r"\b(bir|ve|ile|için|olan|üzerinde|yazan|yazısı|yanında|arkada|renkli|duran)\b", re.I)


def is_english(s: str) -> bool:
    """Tırnak dışında İngilizce mi? Türkçe özel adlar (İznik, Ortaköy) serbest."""
    bare = QUOTED.sub(" ", s)
    w = re.findall(r"[^\W\d_]+", bare.lower())
    return bool(w) and sum(x in ENGLISH for x in w) >= 0.12 * len(w) and not TURKISH.search(bare)


def accept(prompt: str, out: str) -> bool:
    """Tırnaklı yazı harfi harfine korunmuş ve tarif gerçekten İngilizce."""
    return 40 <= len(out) <= 1200 and quotes(prompt) == quotes(out) and is_english(out)


def expand(short: str, write: Callable[[str, int], str], tries: int = 3) -> str:
    """`write(istem, deneme)` modelin ham çıktısını verir. İngilizce yazılmış isteme dokunulmaz."""
    short = " ".join(short.split())
    if is_english(short):
        return short
    for k in range(tries):
        long = " ".join(write(short, k).split())
        if accept(short, long):
            return long
    return short


class Bilge:
    """Eğitilmiş LoRA ile yazar. `lora=None`: eğitilmemiş taban model (karşılaştırma için)."""

    def __init__(self, lora: str | None, model: str = "", revision: str = "main"):
        from .train import PromptCfg, load_base

        self.tok, self.model, self.dtype = load_base(PromptCfg(model=model, revision=revision) if model else PromptCfg())
        if lora:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, lora)
        self.model.eval()

    def __call__(self, short: str, k: int = 0) -> str:
        import torch

        from .train import head_ids

        ids = torch.tensor([head_ids(self.tok, short)], device=self.model.device)
        eos = self.tok.eos_token_id
        torch.manual_seed(1000 + k)
        with torch.inference_mode(), torch.autocast("cuda", self.dtype):
            out = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=220,
                do_sample=True,
                temperature=0.6 + 0.1 * k,
                top_p=0.9,
                repetition_penalty=1.0,  # Bilge'nin varsayılanı 1,1: istemdeki harfleri cezalandırıp tırnaklı yazıyı bozuyordu
                eos_token_id=eos,
                pad_token_id=eos,
            )[0, ids.shape[1] :]
        # Bitiş işareti yoksa cümle yarım kalmıştır: kullanma
        return self.tok.decode(out[:-1], skip_special_tokens=True).strip() if out[-1].item() == eos else ""


def report(prompts: list[str], write: Callable[[str, int], str]) -> str:
    """Ayarları karşılaştırmak için: ilk denemede denetimi geçen istem sayısı ve metinler."""
    rows = [(s, " ".join(write(s, 0).split())) for s in prompts]
    good = [accept(s, x) for s, x in rows]
    text = [quotes(s) == quotes(x) for s, x in rows if quotes(s)]
    head = f"İlk denemede kullanılabilir: {sum(good)}/{len(rows)} · tırnaklı yazı aynı: {sum(text)}/{len(text)}\n"
    return "\n".join([head, *(f"- {'' if g else '✗ '}**{s}**\n  {x}" for (s, x), g in zip(rows, good, strict=True))]) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="kısa istem → ayrıntılı tarif")
    p.add_argument("prompts", nargs="*")
    p.add_argument("--lora", help="boş: eğitilmemiş taban model")
    p.add_argument("--model", default="", help="taban modelin yerel klasörü (boş: Hugging Face)")
    p.add_argument("--file", type=Path, help="satır başına bir istem; # ile başlayan atlanır")
    p.add_argument("--report", type=Path, help="tek denemeli karşılaştırma raporunu bu dosyaya yaz")
    a = p.parse_args(argv)
    lines = a.file.read_text(encoding="utf-8").splitlines() if a.file else []
    prompts = a.prompts + [x.strip() for x in lines if x.strip() and not x.startswith("#")]
    w = Bilge(a.lora, a.model)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(report(prompts, w), encoding="utf-8")
        print(a.report.read_text(encoding="utf-8").split("\n")[0])
        return
    for s in prompts:
        print(f"- {s}\n  {expand(s, w)}\n", flush=True)


if __name__ == "__main__":
    main()
