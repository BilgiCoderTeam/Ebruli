"""Ebruli'nin ek parçasını Z-Image'ın görsel modeline işler: tam model, diffusers düzeninde (transformer/). Yerinde yazar, ek bellek istemez.
Kullanım: birlestir.py <hedef klasör>   (12,3 GB yer ister)"""
import json, struct, sys
from pathlib import Path
import numpy as np
from huggingface_hub import snapshot_download

TABAN, SURUM = "Tongyi-MAI/Z-Image", "04cc4abb7c5069926f75c9bfde9ef43d49423021"  # ebruli_pipeline.py ile aynı
LORA = Path(__file__).parent / "model/ebruli-2.5.0.safetensors"
H = Path(sys.argv[1])
snapshot_download(TABAN, revision=SURUM, allow_patterns=["transformer/*"], local_dir=H)

def ac(p, kip):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        b = json.loads(f.read(n))
    b.pop("__metadata__", None)
    return b, np.memmap(p, np.uint8, kip, offset=8 + n)

def oku(b, m, k, tur):
    s, e = b[k]["data_offsets"]
    return m[s:e].view(tur).reshape(b[k]["shape"])

def bf32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)

def f32b(x):  # en yakına, eşitlikte çifte yuvarlar (torch ile aynı)
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

lb, lm = ac(LORA, "r")
ek = {k.removeprefix("transformer.").removesuffix(".lora_A.weight") + ".weight": k.removesuffix(".lora_A.weight") for k in lb if k.endswith(".lora_A.weight")}
assert len(ek) * 2 == len(lb)
islenen, toplam, fark = 0, 0, []
for p in sorted((H / "transformer").glob("*.safetensors")):
    b, m = ac(p, "r+")
    for k, v in b.items():
        toplam += int(np.prod(v["shape"]))
        if k not in ek:
            continue
        assert v["dtype"] == "BF16", (k, v["dtype"])
        a, d = (oku(lb, lm, f"{ek[k]}.lora_{x}.weight", np.float16).astype(np.float32) for x in "AB")
        w = oku(b, m, k, np.uint16)
        eski = bf32(np.array(w))
        y = f32b(eski + d @ a)
        assert np.isfinite(bf32(y)).all(), k
        fark.append(float(np.linalg.norm(bf32(y) - eski) / np.linalg.norm(eski)))
        w[...] = y
        islenen += 1
    m.flush()
assert islenen == len(ek), (islenen, len(ek))
print(f"işlenen katman {islenen}, parametre {toplam:,}, ağırlık değişimi %{100*min(fark):.2f} - %{100*max(fark):.2f}")
