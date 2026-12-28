"""Sınav klasöründeki bütün görselleri (ön izlemeler dahil, `210@15.webp`) okuyucularla okur; harf tablosunu ve ön izlemenin sonla uyumunu yazar.

    python scripts/oku_hepsi.py outputs/t4/son-en --okuyucu outputs/okuyucu/t4b --okuyucu outputs/okuyucu/t4c
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ebruli.eval_text import align, fold, table


def far(target: str, got: str) -> int:
    return sum(x != y for x, y in align(fold(target), fold(got)))


def agreement(rows: list[dict], texts: dict[str, list[str]]) -> str:
    """Ön izlemede "doğru" denenler sonda da doğru mu? Yarıda vazgeçmenin işe yarayıp yaramadığını gösterir."""
    n: dict[int, dict] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        def ok(name: str, want: str = fold(r["yazi"])) -> bool:
            return any(fold(t) == want for t in texts[name])

        for k in (k for k in texts if k.startswith(f"{r['id']}@")):
            n[int(k.split("@")[1])][ok(k), ok(r["id"])] += 1
    out = ["| Adım | İkisi de doğru | Yalnız ön izleme doğru | Yalnız son hâli doğru | İkisi de yanlış |", "|---|---|---|---|---|"]
    out += [f"| {s} | {c[True, True]} | {c[True, False]} | {c[False, True]} | {c[False, False]} |" for s, c in sorted(n.items())]
    return "\n".join(out) if n else ""


def main() -> None:
    from ebruli.reader.train import Encoder, load, read

    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--okuyucu", action="append", required=True)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    enc, texts = Encoder(), {d: defaultdict(list) for d in a.dirs}
    for lora in a.okuyucu:
        model, dtype = load(lora=lora)
        for d in a.dirs:
            fs = sorted(f for f in d.glob("*.webp") if not f.name.startswith("."))
            for f, t in zip(fs, read(model, enc, dtype, fs, a.batch), strict=True):
                texts[d][f.stem].append(t)
        del model
    for d in a.dirs:
        (d / "okunan.json").write_text(json.dumps(texts[d], ensure_ascii=False, indent=0), encoding="utf-8")
        rows = [r for r in map(json.loads, (d / "istemler.jsonl").read_text(encoding="utf-8").splitlines()) if r["id"] in texts[d]]
        rows = [{**r, "okunan": min(texts[d][r["id"]], key=lambda t, y=r["yazi"]: far(y, t)), "okuyucular": texts[d][r["id"]]} for r in rows]
        (d / "okuma.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        if s := agreement(rows, texts[d]):
            print(s, flush=True)
    print(table(a.dirs))


if __name__ == "__main__":
    main()
