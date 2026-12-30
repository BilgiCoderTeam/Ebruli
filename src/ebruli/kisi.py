"""İnsan geçen isteklerde istenmeyen açık giyim ve cinsel görünüm önlenir. İstenmediği hâlde çıkıyordu ("anime tarzında şemsiyeli bir kız").

Bu bir varsayılan ayardır, tam güvence değildir: herkese açık sayfada istek süzgeci de gerekir.
"""

from __future__ import annotations

import re

UZAK = "nudity, cleavage, revealing clothes, lingerie, swimsuit, sexualized, suggestive pose, exaggerated breasts"
YAZISIZ = "text, letters, words, caption, handwriting, watermark, signature"  # yazı istenmeyen istekte: istekteki sözcükler görsele yazılıyordu
_KISI = re.compile(
    r"\b(girls?|boys?|wom[ae]n|m[ae]n|lady|ladies|child(ren)?|kids?|teen\w*|person|people|student\w*|bride|mother|daughter|sister|princess|nurse|dancer\w*|"
    r"anime|manga|characters?|portrait|k[ıi]z|k[ıi]z(ı|lar|lari|ları)|kad[ıi]n\w*|çocuk\w*|genç\w*|öğrenci\w*|gelin\w*|anne\w*|prenses\w*|hemşire\w*|insan\w*|"
    r"erkek\w*|adam\w*|portre\w*)\b", re.I)


def uzak(istem: str, yazi: bool) -> str:
    """Olumsuz istem: insan varsa açık giyim, yazı istenmiyorsa yazı."""
    return ", ".join(x for x in (UZAK if kisi_var(istem) else "", "" if yazi else YAZISIZ) if x)


def kisi_var(istem: str) -> bool:
    return bool(_KISI.search(istem))
