"""İstekte geçen bilinen adları Vikipedi'den tanır: "barış manço sahnede" → "Barış Manço (Türk Anadolu rock müziği sanatçısı) sahnede".

Eğitim gerekmez, ezber yoktur. Ağ yoksa ya da ad bulunmazsa istek değişmeden döner. Tırnaktaki yazıya dokunulmaz.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from collections.abc import Callable
from functools import lru_cache

from .prompt.pairs import QUOTED

ADRES = "https://tr.wikipedia.org/w/api.php?"
_KELIME = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def buyuk(k: str) -> str:
    return k[0].replace("i", "İ").replace("ı", "I").upper() + k[1:].replace("I", "ı").replace("İ", "i").lower()


def adaylar(istek: str) -> dict[str, tuple[int, int]]:
    """2-4 kelimelik öbekler, baş harfleri büyütülmüş → istekteki yeri. Ek kesmeyle ayrılmışsa atılır; öbek noktalama ya da tırnak aşmaz."""
    yasak = [m.span() for m in QUOTED.finditer(istek)]
    k = [m for m in _KELIME.finditer(istek) if not any(a <= m.start() < b for a, b in yasak)]
    out = {}
    for n in (4, 3, 2):
        for i in range(len(k) - n + 1):
            p = k[i:i + n]
            if any(istek[x.end():y.start()].strip() or re.search("['’]", x[0]) for x, y in zip(p, p[1:], strict=False)):
                continue
            son = re.split("['’]", p[-1][0])[0]
            out.setdefault(" ".join([*(buyuk(x[0]) for x in p[:-1]), buyuk(son)]), (p[0].start(), p[-1].start() + len(son)))
    return dict(list(out.items())[:50])  # tek istekte en çok 50 başlık sorulur


@lru_cache(maxsize=2048)
def sor(basliklar: tuple[str, ...]) -> dict[str, str]:
    """Başlık → kısa açıklama. Yalnız özel ad sayılan, açıklaması olan ve anlam ayrımı olmayan sayfalar."""
    q = dict(action="query", format="json", formatversion="2", redirects="1", prop="description|pageprops", ppprop="disambiguation", titles="|".join(basliklar))
    r = urllib.request.Request(ADRES + urllib.parse.urlencode(q), headers={"User-Agent": "generic-lookup/0.1"})
    with urllib.request.urlopen(r, timeout=3) as f:
        d = json.load(f).get("query", {})
    yon = {x["from"]: x["to"] for x in d.get("redirects", [])}
    acik = {p["title"]: p["description"] for p in d.get("pages", []) if p.get("description") and "disambiguation" not in p.get("pageprops", {})}
    return {b: acik[h] for b in basliklar if (h := yon.get(b, b)) in acik and all(w[0].isupper() for w in h.split() if w not in ("ve", "ile"))}


def tani(istek: str, sor: Callable[[tuple[str, ...]], dict[str, str]] = sor) -> str:
    aday = adaylar(istek)
    try:
        bilinen = sor(tuple(aday)) if aday else {}
    except (OSError, ValueError):
        return istek
    for ad, (a, b) in aday.items():  # uzun öbek önce
        if ad in bilinen:
            acik = re.sub(r"\s*\([^)]*\)", "", bilinen[ad]).split(",")[0].strip()
            return f"{istek[:a]}{ad} ({acik}){istek[b:]}" if 0 < len(acik) <= 80 else istek
    return istek
