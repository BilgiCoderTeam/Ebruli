"""İnsan geçen isteklerde istenmeyen açık giyim ve cinsel görünüm önlenir. İstenmediği hâlde çıkıyordu ("anime tarzında şemsiyeli bir kız").

Bu bir varsayılan ayardır, tam güvence değildir: herkese açık sayfada istek süzgeci de gerekir.
"""

from __future__ import annotations

import re

UZAK = "nudity, cleavage, revealing clothes, lingerie, swimsuit, sexualized, suggestive pose, exaggerated breasts"
_KISI = re.compile(
    r"\b(girls?|boys?|wom[ae]n|m[ae]n|lady|ladies|child(ren)?|kids?|teen\w*|person|people|student\w*|bride|mother|daughter|sister|princess|nurse|dancer\w*|"
    r"anime|manga|characters?|portrait|k[ıi]z|k[ıi]z(ı|lar|lari|ları)|kad[ıi]n\w*|çocuk\w*|genç\w*|öğrenci\w*|gelin\w*|anne\w*|prenses\w*|hemşire\w*|insan\w*|"
    r"erkek\w*|adam\w*|portre\w*)\b", re.I)


def kisi_var(istem: str) -> bool:
    return bool(_KISI.search(istem))
