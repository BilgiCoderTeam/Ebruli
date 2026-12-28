"""Görsele yazılacak yazının harflerini istemin sonuna tek tek ekler. Eğitim, çizim ve sınav aynı eki kullanır.

Metin kodlayıcı heceleri görür, harfleri değil: "Büyükşehir" iki üç parça olarak gelir, içindeki harfler belli olmaz. Harfler ayrıca
söylenince model hiç eğitilmeden bile düzeliyor (DEVLOG, 28 Aralık 2026).
"""

from __future__ import annotations

import re

from .prompt.pairs import QUOTED

TURKISH = re.compile(r"[ğüşıöçİĞÜŞÖÇ]|(?i:\b(bir|ve|yazan|beyaz|siyah|tabela|duvar)\b)")  # harf kümesine I bayrağı verme: ı ile i eşleşir


def spell(prompt: str) -> str:
    words = [w for t in QUOTED.findall(prompt) for w in "".join(t).split()]
    if not words:
        return prompt
    label = "Yazının harfleri" if TURKISH.search(QUOTED.sub("", prompt)) else "Letters of the text"
    return f"{prompt.rstrip(' .')}. {label}: {', '.join(' '.join(w) for w in words)}."
