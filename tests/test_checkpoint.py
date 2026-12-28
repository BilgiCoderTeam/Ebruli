"""Eğitim kaydı: yarım kayıt yok, dolu disk ve bozuk kayıt eğitimi düşürmez, işaret gelince kaydedip çıkar."""

import json
import math
import os
import signal
import subprocess
import sys
from collections import namedtuple

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from ebruli import train  # noqa: E402
from ebruli.config import Config  # noqa: E402
from test_model import tiny, with_lora  # noqa: E402


@pytest.fixture
def tr(tmp_path):
    t = train.Trainer.__new__(train.Trainer)
    t.cfg, t.out, t.net = Config(), tmp_path, with_lora(tiny(), 1)
    t.cfg.train.keep_checkpoints = 2
    t.params = [p for p in t.net.parameters() if p.requires_grad]
    t.opt, t.ema = torch.optim.AdamW(t.params, lr=1e-2), train.Ema(t.params, 0.9)
    t.step, t.best, t.bad, t.stop, t.peer = 0, math.inf, 0, "", None
    return t


def go(t, step: int) -> list:
    for p in t.params:
        p.grad = torch.ones_like(p)
    t.opt.step()
    t.ema.update()
    t.step = step
    assert t._save(f"step-{step}")
    return [p.detach().clone() for p in t.params]


def warnings(t) -> str:
    return " ".join(json.loads(x).get("uyari", "") for x in (t.out / "log.jsonl").read_text(encoding="utf-8").splitlines())


def test_resume_skips_a_broken_checkpoint(tr):
    go(tr, 10)
    good, last = go(tr, 20), go(tr, 30)
    assert [d.name for d in tr._steps()] == ["step-20", "step-30"]
    tr.step = 0
    tr.resume()
    assert tr.step == 30 and all(torch.equal(a, b) for a, b in zip(tr.params, last, strict=True))
    f = tr.out / "step-30" / "state.pt"
    f.write_bytes(f.read_bytes()[:5000])  # yarım kalmış dosya
    tr.resume()
    assert tr.step == 20 and all(torch.equal(a, b) for a, b in zip(tr.params, good, strict=True)) and "step-30 açılamadı" in warnings(tr)


def test_full_disk_and_nan_do_not_kill_training_or_the_last_good_save(tr, monkeypatch):
    go(tr, 10)
    usage = namedtuple("usage", "total used free")
    with monkeypatch.context() as m:
        m.setattr(train.shutil, "disk_usage", lambda _: usage(1, 1, 1000))
        assert tr._save("step-20") is None and tr._save("best") is None
        with pytest.raises(OSError):
            tr._save("last")  # son model kaydedilemiyorsa sessiz kalma
    assert "boş yer" in warnings(tr) and not list(tr.out.glob(".*.tmp"))
    go(tr, 30)
    with torch.no_grad():
        tr.params[0][0, 0] = math.nan
    assert tr._save("step-40") is None
    with pytest.raises(RuntimeError, match="bozuk sayı"):
        tr._save("last")
    assert [d.name for d in tr._steps()] == ["step-30"] and "bozuk sayı" in warnings(tr)


def test_full_disk_drops_old_steps_for_the_final_model(tr, monkeypatch):
    go(tr, 10)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(train.shutil, "disk_usage", lambda _: usage(1, 1, 1000 if tr._steps() else 10**12))
    assert tr._save("last").name == "last" and not tr._steps()


def test_full_disk_drops_old_steps_in_shared_training(tr, monkeypatch):
    go(tr, 10)
    tr.peer, usage = object(), namedtuple("usage", "total used free")  # ağırlığın son hâli merkezde de duruyor
    monkeypatch.setattr(train.shutil, "disk_usage", lambda _: usage(1, 1, 1000 if tr._steps() else 10**12))
    go(tr, 20)
    assert [d.name for d in tr._steps()] == ["step-20"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA gerekli")
def test_ring_counts_only_while_the_layout_is_open(tr, monkeypatch):
    seen, z = [], torch.zeros(1, 16, 8, 8)
    monkeypatch.setattr(train, "encode_text", lambda tok, enc, caps, n: caps)
    monkeypatch.setattr(train, "anchored_loss", lambda *a: seen.append(a[8].unique().tolist()) or torch.zeros(1))
    tr.tok, tr.enc, tr.cfg.train.anchor, tr.cfg.train.text_ring = None, None, True, 0.6
    b = {"z": z, "caption": ["a"], "ref": ["b"], "source": ["yazi_sahne"], "mask": [torch.tensor([[0.0, 0.25, 1.0]])]}
    for s in (0.9, 0.5):
        tr._loss(b, torch.tensor([s]), z)
    assert seen == [[0, 0.25, 1], [0, 1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA gerekli")
def test_pair_step_learns_to_tell_two_texts_apart(tr, monkeypatch):
    """Aynı görsel, iki tarif: adımlardan sonra görseldekini söyleyen tarifin hatası belirgin biçimde daha küçük olur."""
    g = torch.Generator().manual_seed(1)
    words = {k: torch.randn(5, 32, generator=g) for k in ("a", "b", "")}
    monkeypatch.setattr(train, "encode_text", lambda tok, enc, caps, n: [words[c].cuda() for c in caps])
    tr.net = tr.net.cuda()
    tr.params = [p for p in tr.net.parameters() if p.requires_grad]
    for p in tr.params:
        p.data = p.data.float()
    tr.lora = [m for m in tr.net.modules() if hasattr(m, "_disable_adapters")]
    tr.tok, tr.enc, t = None, None, tr.cfg.train
    t.push, t.push_tau, t.text_boost, t.distill_weight = 1.0, 0.05, 4.0, 1.0
    x = {k: torch.randn(1, 16, 8, 8, generator=g) for k in "ab"}
    m = torch.zeros(8, 8)
    m[2:6, 1:7] = 1
    sigma, opt = torch.tensor([0.9]), torch.optim.AdamW(tr.params, lr=3e-3)

    def item(k: str, other: str) -> dict:
        return {"z": x[k], "caption": [k], "neg": [other], "ref": [""], "source": ["harf"], "mask": [m], "diff": [m]}

    def gap() -> float:
        out = 0.0
        for k, o in ("ab", "ba"):
            noise = torch.randn(1, 16, 8, 8, generator=torch.Generator().manual_seed(9))
            wrong, right = tr._gap(item(k, o), sigma, noise)[-1], tr._gap(item(o, k) | {"z": x[k]}, sigma, noise)[-1]
            out += (wrong - right).item() / 2
        return out

    before = gap()
    for _i in range(60):
        opt.zero_grad()
        for k, o in ("ab", "ba"):
            assert torch.isfinite(tr._pair_step(item(k, o), sigma, torch.randn(1, 16, 8, 8, generator=g), 2))
        opt.step()
    assert gap() > before + 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA gerekli")
def test_prefer_step_moves_toward_the_better_picture(tr, monkeypatch):
    g = torch.Generator().manual_seed(2)
    text = torch.randn(5, 32, generator=g)
    monkeypatch.setattr(train, "encode_text", lambda tok, enc, caps, n: [text.cuda() for _ in caps])
    tr.net = tr.net.cuda()
    tr.params = [p for p in tr.net.parameters() if p.requires_grad]
    for p in tr.params:
        p.data = p.data.float()
    tr.lora = [m for m in tr.net.modules() if hasattr(m, "_disable_adapters")]
    tr.tok, tr.enc, t = None, None, tr.cfg.train
    t.push, t.prefer_tau = 1.0, 0.05
    good, bad = (torch.randn(1, 16, 8, 8, generator=g) for _ in range(2))
    b, sigma, opt = {"z": good, "worse": [bad[0]], "caption": ["a"]}, torch.tensor([0.9]), torch.optim.AdamW(tr.params, lr=3e-3)

    def gap() -> float:
        eps, s = torch.randn(1, 16, 8, 8, generator=torch.Generator().manual_seed(5)).cuda(), sigma.cuda()
        return (tr._gain(bad.cuda(), eps, s, [text.cuda()]) - tr._gain(good.cuda(), eps, s, [text.cuda()])).item()

    before = gap()
    for _ in range(40):
        opt.zero_grad()
        assert torch.isfinite(tr._prefer_step(b, sigma, torch.randn(1, 16, 8, 8, generator=g), 1))
        opt.step()
    assert gap() > before + 0.02


def test_data_workers_survive_a_shutdown_signal():
    """Makine kapanırken işaret bütün süreçlere gider; yardımcılar ölürse DataLoader ana süreci hatayla düşürür."""
    code = """
import os, signal
from torch.utils.data import DataLoader
from ebruli.train import deaf, reap
it = iter(DataLoader(range(64), batch_size=1, num_workers=2, worker_init_fn=deaf, persistent_workers=True))
got = [next(it).item() for _ in range(4)]
for w in it._workers:
    os.kill(w.pid, signal.SIGTERM)
got += [next(it).item() for _ in range(20)]
print(got == list(range(24)) and all(w.is_alive() for w in it._workers), flush=True)
reap()  # olmazsa çıkışta takılır
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "True", r.stderr[-800:]


def test_signal_asks_for_a_save(tr):
    old = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, tr._on_signal)
        os.kill(os.getpid(), signal.SIGTERM)
        assert tr.stop == "SIGTERM" and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, old)
