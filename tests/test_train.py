import json
import random
from contextlib import contextmanager

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import save_file  # noqa: E402

from ebruli.config import Config  # noqa: E402
from ebruli.data.dataset import BucketSampler, LatentDataset, collate, head, pick_caption, pick_pair, text_weight  # noqa: E402
from ebruli.data.latents import latent_path  # noqa: E402
from ebruli.data.manifest import Record, append  # noqa: E402
from ebruli.flow import distill_loss, flow_loss, sample_u, shift_sigma, to_sigma  # noqa: E402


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


def test_distill_target_is_the_base_model_with_the_english_caption():
    lora, base_only = torch.nn.Parameter(torch.zeros(())), []

    def model(x, t, text, return_dict):
        return ([v.unsqueeze(1) * 0 + text[0] + (0 if base_only else lora) for v in torch.stack(x).squeeze(2)],)

    @contextmanager
    def teacher():
        base_only.append(1)
        yield
        base_only.clear()

    z, en, tr = torch.randn(1, 16, 8, 8), torch.tensor(1.0), torch.tensor(0.4)
    args = (model, teacher, z, torch.randn_like(z), torch.tensor([0.5]))
    assert distill_loss(*args, [en], [en], torch.float32).item() == 0  # LoRA etkisizken İngilizcede fark yok
    loss = distill_loss(*args, [tr], [en], torch.float32)
    assert loss.item() == pytest.approx(0.36)
    loss.sum().backward()
    assert lora.grad.item() == pytest.approx(-1.2)  # gradyan yalnız öğrenciden; adım LoRA'yı büyütür: Türkçe cevap İngilizceye yaklaşır


def test_shift_matches_scheduler():
    d = pytest.importorskip("diffusers")
    s = d.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=6.0)
    u = torch.arange(1000, 0, -1) / 1000
    assert torch.allclose(shift_sigma(u, 6.0), s.sigmas[:1000].float(), atol=1e-5)


def test_sigma_range():
    u = torch.cat([sample_u(512), torch.tensor([0.0, 1.0])])
    for mode in ("uniform", "logit_normal"):
        s = to_sigma(u, 6.0, mode)
        assert s.min() > 0 and s.max() <= 1
    grid = (torch.arange(20000) + 0.5) / 20000
    part = lambda shift, mode, lo, hi: ((to_sigma(grid, shift, mode) > lo) & (to_sigma(grid, shift, mode) <= hi)).float().mean().item()  # noqa: E731
    assert part(6.0, "uniform", 0, 0.3) == pytest.approx(0.067, abs=0.002)
    assert part(6.0, "logit_normal", 0, 0.3) < 0.006  # "ince ayrıntıya kayar" sanılır, tersidir
    assert part(3.0, "logit_normal", 0.3, 0.85) > 0.68 > 0.43 > part(6.0, "uniform", 0.3, 0.85)


def test_text_weight_follows_the_crop():
    # 1200×600 görsel 512×512'ye: iki yandan kırpılır. Yazı görselin tam ortasında, üst yarıda
    w = text_weight([[[0.4, 0.1], [0.6, 0.1], [0.6, 0.4], [0.4, 0.4]]], 1200, 600, (512, 512), 4.0)
    assert w.shape == (64, 64) and w.mean().item() == pytest.approx(1)
    assert (w[16, 32] / w[60, 32]).item() == pytest.approx(4) and w[16, 2] == w[60, 32]
    ys, xs = torch.nonzero(w > w.min(), as_tuple=True)
    assert abs(xs.float().mean() - 31.5) < 1 and abs(ys.float().mean() - 16) < 1
    x, n = torch.zeros(1, 16, 64, 64), torch.randn(1, 16, 64, 64)
    zero = lambda x, t, text, return_dict: ([v * 0 for v in x],)  # noqa: E731
    assert flow_loss(zero, x, n, torch.tensor([0.5]), [None], torch.float32, w[None]).item() == pytest.approx((n.square() * w).mean().item())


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


def test_distill_pairs_say_the_same_thing(ds):
    r, rng = Record("a", "a", "", 1, 1, ["Bir kedi. Kar var."], ["A cat. It snows."]), random.Random(0)
    c = {pick_pair(r, rng, 0.1, 0.3) for _ in range(2000)}
    assert c == {("", ""), ("Bir kedi. Kar var.",) + tuple(r.en), ("Bir kedi.", "A cat."), ("A cat.", "A cat."), (r.en[0], r.en[0])}
    ds.cfg.train.distill = ["bol"]
    for i, r in enumerate(ds.rows[:60]):
        x = [ds[(i, k)] for k in range(20)]
        assert all(e["ref"] == ("A house" if r.source == "bol" else None) for e in x if e["caption"])
        assert all(e["ref"] == "" for e in x if not e["caption"])  # boş istemin hedefi her kaynakta taban model


def test_english_captions_and_broken_quotes(ds, tmp_path):
    ds.cfg.data.english = str(tmp_path / "en.jsonl")
    first = ds.rows[0].id
    (tmp_path / "en.jsonl").write_text(json.dumps({"id": first, "en": ["A stone house"]}), encoding="utf-8")
    assert {r.id: r.en for r in LatentDataset(ds.cfg, "train").rows}[first] == ["A house", "A stone house"]
    rs = [Record("yazi_sahne:1", "yazi_sahne", "x.jpg", 1024, 1024, ['Tabela: "Aç'])]
    p = latent_path(ds.cfg, rs[0].id)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_file({"z": torch.zeros(16, 128, 128).half()}, p)
    append(ds.cfg.data.manifest, rs)
    ds.cfg.data.weights = {}
    with pytest.raises(ValueError, match="tırnağı eksik"):
        LatentDataset(ds.cfg, rs[0].split)


def test_head_keeps_the_text_in_the_picture():
    assert head("Bir. İki. Üç.", 2) == "Bir. İki."
    assert head('Bir sokak. Tabelada "Fırın" yazıyor. Akşam.', 1) == 'Bir sokak. Tabelada "Fırın" yazıyor. Akşam.'
    assert head('Tabelada "Fırın" yazıyor. Bir sokak. Akşam.', 1) == 'Tabelada "Fırın" yazıyor.'


def test_caption_variety():
    r, rng = Record("a", "a", "", 1, 1, ["Bir. İki. Üç. Dört."], ["one"]), random.Random(0)
    c = [pick_caption(r, rng, 0.1, 0.15) for _ in range(3000)]
    assert 0.07 < c.count("") / 3000 < 0.13
    assert "one" in c and "Bir." in c and r.tr[0] in c
