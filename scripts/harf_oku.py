"""Harf sınavı klasörlerini iki okuyucuyla okur; hedefe yakın okuyan esas alınır (insanla uyum %91,7, DEVLOG 26 Aralık 2026).

    python scripts/harf_oku.py outputs/harf-son outputs/harf-son-en --okuyucu outputs/okuyucu/t4b --okuyucu outputs/okuyucu/t4c
"""

import argparse
import json
from pathlib import Path

from ebruli.eval_text import align, fold, table
from ebruli.reader.train import Encoder, load, read


def far(target: str, got: str) -> int:
    return sum(x != y for x, y in align(fold(target), fold(got)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--okuyucu", action="append", required=True)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    enc, got = Encoder(), {}
    for lora in a.okuyucu:
        model, dtype = load(lora=lora)
        for d in a.dirs:
            rows = [r for r in map(json.loads, (d / "istemler.jsonl").read_text(encoding="utf-8").splitlines()) if (d / f"{r['id']}.webp").exists()]
            for r, t in zip(rows, read(model, enc, dtype, [d / f"{r['id']}.webp" for r in rows], a.batch), strict=True):
                got.setdefault((d, r["id"]), (r, []))[1].append(t)
        del model
    for d in a.dirs:
        rows = [{**r, "okunan": min(ts, key=lambda t, y=r["yazi"]: far(y, t)), "okuyucular": ts} for (k, _), (r, ts) in got.items() if k == d]
        (d / "okuma.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(table(a.dirs))


if __name__ == "__main__":
    main()
