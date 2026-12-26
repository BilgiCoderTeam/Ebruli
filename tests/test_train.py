import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import save_file  # noqa: E402

from ebruli.config import Config  # noqa: E402
from ebruli.data.dataset import BucketSampler, LatentDataset, collate, pick_caption  # noqa: E402
from ebruli.data.latents import latent_path  # noqa: E402
from ebruli.data.manifest import Record, append  # noqa: E402
from ebruli.flow import flow_loss, sample_sigma, shift_sigma  # noqa: E402


def test_perfect_model_has_zero_loss():
    """İşaret ve zaman yönü: Z-Image x0-ε verir ve zamanı 1-σ olarak alır."""
    x0, eps, sigma = torch.randn(3, 16, 8, 12), torch.randn(3, 16, 8, 12), torch.tensor([0.1, 0.5, 0.9])

    def model(x, t, text, return_dict):
        assert not return_dict and len(text) == 3 and x[0].shape == (16, 1, 8, 12)
        assert torch.allclose(t, 1 - sigma)
        s = sigma.view(-1, 1, 1, 1)
        assert torch.allclose(torch.stack(x).squeeze(2), (1 - s) * x0 + s * eps)
        return ([v.unsqueeze(1) for v in x0 - eps],)

    assert flow_loss(model, x0, eps, sigma, [None] * 3, torch.float32).max() < 1e-10


def test_shift_matches_scheduler():
    d = pytest.importorskip("diffusers")
    s = d.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=6.0)
    u = torch.arange(1000, 0, -1) / 1000
    assert torch.allclose(shift_sigma(u, 6.0), s.sigmas[:1000].float(), atol=1e-5)


def test_sigma_range():
    for mode in ("uniform", "logit_normal"):
        s = sample_sigma(512, 6.0, mode)
        assert s.min() > 0 and s.max() <= 1


@pytest.fixture
def ds(tmp_path):
    cfg = Config()
    cfg.data.manifest, cfg.data.cache = str(tmp_path / "m.jsonl"), str(tmp_path / "z")
    rs = []
    for i in range(400):
        src, (w, h) = ("nadir" if i % 10 == 0 else "bol"), random.Random(i).choice([(1024, 1024), (1280, 832)])
        rs.append(Record(f"{src}:{i}", src, "x.jpg", w, h, ["Bir ev", "İki ev"], ["A house"]))
        p = latent_path(cfg, rs[-1].id)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_file({"z": torch.zeros(16, h // 8, w // 8).half()}, p)
    append(cfg.data.manifest, rs)
    cfg.data.weights = {"bol": 0.5, "nadir": 0.5}
    return LatentDataset(cfg, "train")


def test_sampler_weights_buckets_and_resume(ds):
    full = list(BucketSampler(ds, 4, 400, seed=1))
    picked = [ds.rows[i].source for b in full for i, _ in b]
    assert 0.42 < picked.count("nadir") / len(picked) < 0.58
    assert all(len({ds.bucket[i] for i, _ in b}) == 1 for b in full)
    assert list(BucketSampler(ds, 4, 400, seed=1, start=150)) == full[150:]
    assert collate([ds[k] for k in full[0]])["z"].shape[0] == 4


def test_train_and_val_do_not_overlap(ds):
    val = LatentDataset(ds.cfg, "val")
    assert not {r.id for r in ds.rows} & {r.id for r in val.rows}


def test_new_captions_come_first(ds, tmp_path):
    ds.cfg.data.captions = str(tmp_path / "c.jsonl")
    first = ds.rows[0].id
    (tmp_path / "c.jsonl").write_text(json.dumps({"id": first, "tr": ["Taş bir ev, kırmızı kapı."]}), encoding="utf-8")
    rows = {r.id: r.tr for r in LatentDataset(ds.cfg, "train").rows}
    assert rows[first] == ["Taş bir ev, kırmızı kapı.", "Bir ev"]
    assert all(v == ["Bir ev", "İki ev"] for k, v in rows.items() if k != first)


def test_caption_variety():
    r, rng = Record("a", "a", "", 1, 1, ["Bir. İki. Üç. Dört."], ["one"]), random.Random(0)
    c = [pick_caption(r, rng, 0.1, 0.15) for _ in range(3000)]
    assert 0.07 < c.count("") / 3000 < 0.13
    assert "one" in c and "Bir." in c and r.tr[0] in c
