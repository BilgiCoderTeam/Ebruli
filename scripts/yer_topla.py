"""Eksik Türkiye konuları: Wikimedia Commons'tan, serbest lisanslı. python scripts/yer_topla.py <klasör> [konu başına]  →  ebruli merge <klasör>"""
import sys
from pathlib import Path

from ebruli.data import collect as c
from ebruli.data.sources import _commons


def kaynak(seed: int = 0, en_cok: int = 45):
    gorulen = set()
    kalan = [x.split("\t") for x in Path("configs/turkiye_yer.tsv").read_text(encoding="utf-8").splitlines() if x and x[0] != "#"]
    for _ in range(4):
        sonra = []
        for kat, konu, tr, en in kalan:
            n = 0
            try:
                for k in kat.split("|"):
                    q = {"generator": "categorymembers", "gcmtitle": f"Category:{k}", "gcmtype": "file", "gcmlimit": 50}
                    for r in _commons(q, konu, en_cok - n):
                        if r.id not in gorulen:
                            gorulen.add(r.id)
                            r.tr, r.en, n = list(dict.fromkeys([f"{konu} fotoğrafı", konu, tr])), [en], n + 1
                            yield r
                    if n >= en_cok:
                        break
            except (RuntimeError, OSError) as e:
                print(f"\n{konu}: sonra ({e})", flush=True)
                sonra.append([kat, konu, tr, en])
        kalan = sonra


if __name__ == "__main__":
    k = Path(sys.argv[1])
    k.mkdir(parents=True, exist_ok=True)
    c.SOURCES["commons_ara"] = lambda seed=0: kaynak(seed, int(sys.argv[2]) if len(sys.argv) > 2 else 80)
    print(c.collect("commons_ara", 5000, str(k), str(k / "manifest.jsonl"), min_side=700, min_free_gb=3.5))
