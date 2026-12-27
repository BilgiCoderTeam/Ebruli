"""Hız ve bellek ölçümü: python scripts/bench.py. Her ayar ayrı süreçte koşar ki bellek ölçümü karışmasın."""

import os
import subprocess
import sys
import time

RUNS = [  # çözünürlük, birlikte geçen görsel, derleme, bellek payı
    (1024, 4, 0, 0), (1024, 1, 0, 0), (1024, 1, 1, 0.2), (1024, 1, 1, 0.4), (768, 1, 1, 0.4), (768, 1, 1, 1.0),
]
TOKENS = [12, 40, 90, 160, 300, 512]


def one(res: int, bs: int, comp: int, budget: float) -> None:
    import random

    import torch
    from peft import LoraConfig

    from ebruli.config import LoraCfg, ModelCfg
    from ebruli.data.buckets import buckets
    from ebruli.flow import flow_loss, sample_u, to_sigma
    from ebruli.model import DTYPE, load_text, load_transformer
    from ebruli.train import speed_up

    m, lo, rng = ModelCfg(), LoraCfg(), random.Random(0)
    text = load_text(m)  # noqa: F841 - eğitimde GPU'da durur, belleğe sayılmalı
    net = load_transformer(m)
    net.add_adapter(LoraConfig(r=lo.rank, lora_alpha=lo.alpha, lora_dropout=lo.dropout, target_modules=lo.targets))
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    speed_up(net, bool(comp), budget)
    warm, n = 10 if comp else 2, 24 // bs
    for i in range(warm + n):
        if i == warm:
            torch.cuda.synchronize()
            t0 = time.time()
        w, h = rng.choice(buckets(res))
        z = torch.randn(bs, 16, h // 8, w // 8, device="cuda")
        caps = [torch.randn(rng.choice(TOKENS), 2560, device="cuda", dtype=DTYPE) for _ in range(bs)]
        with torch.autocast("cuda", DTYPE):
            flow_loss(net, z, torch.randn_like(z), to_sigma(sample_u(bs), 6.0).cuda(), caps, DTYPE).mean().backward()
    torch.cuda.synchronize()
    speed, peak = n * bs / (time.time() - t0), torch.cuda.max_memory_allocated() / 1e9
    print(f"{res}px birlikte={bs} derleme={comp} pay={budget}: {speed:.2f} görsel/sn, tepe {peak:.1f} GB", flush=True)


if len(sys.argv) > 1:
    r = sys.argv[1:]
    one(int(r[0]), int(r[1]), int(r[2]), float(r[3]))
else:
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    for run in RUNS:
        p = subprocess.run([sys.executable, __file__, *map(str, run)], capture_output=True, text=True, env=env)
        print(p.stdout.strip() or f"{run}: {'bellek yetmedi' if 'OutOfMemory' in p.stderr else p.stderr[-300:]}", flush=True)
