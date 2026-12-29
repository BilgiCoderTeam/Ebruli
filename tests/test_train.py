import json
import random
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import save_file  # noqa: E402

from ebruli.config import Config  # noqa: E402
from ebruli.data.dataset import BucketSampler, LatentDataset, collate, head, pick_caption, pick_pair, reference, text_mask, text_weight  # noqa: E402
from ebruli.data.latents import latent_path  # noqa: E402
from ebruli.data.manifest import Record, append  # noqa: E402
from ebruli.flow import anchored_loss, distill_loss, flow_loss, match_loss, rollout, sample_u, shift_sigma, to_sigma  # noqa: E402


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


def test_anchored_loss_learns_only_the_letters_from_the_picture():
    """Yazının dışında görselin kendisi hiç görünmez: pürüzsüz Blender sahnesi bulanıklık öğretemez."""
    x0, eps, sigma = torch.randn(1, 16, 8, 8), torch.randn(1, 16, 8, 8), torch.tensor([0.5])
    m = torch.zeros(1, 8, 8)
    m[:, 2:4, 1:7] = 1
    out, base_only = torch.nn.Parameter(torch.zeros(1, 16, 8, 8)), []
    base = torch.full_like(x0, 0.3)

    def model(x, t, text, return_dict):
        return ([-v.unsqueeze(1) for v in (base if base_only else out)],)

    @contextmanager
    def teacher():
        base_only.append(1)
        yield
        base_only.clear()

    loss = lambda x: anchored_loss(model, teacher, x, eps, sigma, [None], [None], torch.float32, m, 4.0, 8.0)  # noqa: E731
    loss(x0).sum().backward()
    best, first = torch.where(m.bool().unsqueeze(1), eps - x0, base), out.grad.clone()
    assert (first.sign() == -best.sign()).all()  # yazıda görsele, dışında taban modele çeker
    out.grad = None
    loss(x0 + 5).sum().backward()
    moved = (out.grad != first).any(dim=1)
    assert (moved == m.bool()).all()  # görsel değişince yalnız yazı bölgesinin gradyanı değişir
    with torch.no_grad():
        out.copy_(best)
    assert loss(x0).item() == pytest.approx(0, abs=1e-9)
    with torch.no_grad():
        out.copy_(best + 1)
    share = m.mean().item()
    assert loss(x0).item() == pytest.approx(4 / (1 + 3 * share) * share + 8 * (1 - share), rel=1e-4)


def test_rollout_follows_the_base_model_like_the_pipeline():
    """Euler adımları ve CFG diffusers'taki ZImagePipeline ile aynı: pos + s·(pos-neg). LoRA yolu etkilemez."""
    d = pytest.importorskip("diffusers")
    base_only, seen = [], []

    def model(x, t, text, return_dict):
        seen.append(bool(base_only))
        x = torch.stack(x).squeeze(2)
        return ([v.unsqueeze(1) for v in (0.3 * x + text[0] + t.view(-1, 1, 1, 1) + (0 if base_only else 9))],)

    @contextmanager
    def teacher():
        base_only.append(1)
        yield
        base_only.clear()

    noise, pos, neg = torch.randn(1, 4, 8, 8), torch.tensor(0.7), torch.tensor(0.2)
    s = d.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=6.0)
    s.set_timesteps(sigmas=[1.0, 0.875, 0.75, 0.625], device="cpu")  # u=0,5'e dört adım
    s.sigmas[-1] = shift_sigma(torch.tensor(0.5), 6.0)
    x = noise.clone()
    for i, t in enumerate(s.timesteps):
        out = [0.3 * x + c + (1 - s.sigmas[i]) for c in (pos, neg)]
        x = s.step(-(out[0] + 4.0 * (out[0] - out[1])), t, x, return_dict=False)[0]
    got, sigma = rollout(model, teacher, noise, [pos], [neg], 0.5, 6.0, torch.float32)
    assert torch.allclose(got, x, atol=1e-5) and sigma.item() == pytest.approx(6 * 0.5 / 3.5)
    assert len(seen) == 8 and all(seen)
    same, one = rollout(model, teacher, noise, [pos], [neg], 1.0, 6.0, torch.float32)
    assert torch.equal(same, noise) and one.item() == 1
    assert match_loss(model, teacher, got, sigma, [pos], [pos], torch.float32).item() == pytest.approx(81, rel=1e-4)


def test_reference_says_the_same_thing():
    r = Record("yazi_sahne:1", "yazi_sahne", "", 1, 1, ["uzun", "orta", "kısa"], ["long", "short"])
    assert [reference(r, c) for c in ("uzun", "orta", "kısa", "long", "short", "", "uzunun başı")] == ["long", "long", "short", "long", "short", "", "long"]
    r.en = ["long", "middle", "short"]
    assert [reference(r, c) for c in r.tr] == r.en
    r.en = []
    assert reference(r, "orta") == "orta"  # İngilizcesi yoksa aynı tarif


def test_anchor_gives_every_picture_a_reference(ds, tmp_path):
    ds.cfg.data.boxes = str(tmp_path / "b.jsonl")
    first = ds.rows[0].id
    (tmp_path / "b.jsonl").write_text(json.dumps({"id": first, "kutu": [[[0.1, 0.1], [0.5, 0.1], [0.5, 0.3], [0.1, 0.3]]]}) + "\n"
                                      + json.dumps({"id": ds.rows[1].id, "kutu": []}), encoding="utf-8")
    ds.cfg.train.distill, ds.cfg.train.anchor = ["bol"], True
    for split in ("train", "val"):
        d = LatentDataset(ds.cfg, split)
        for i, r in enumerate(d.rows[:40]):
            for e in (d[(i, k)] for k in range(20)):
                assert e["ref"] == ("" if not e["caption"] else "A house" if split == "train" or r.source == "bol" else None)
                assert (e["mask"] is not None) == (r.id == first and e["caption"] != "")


def test_ring_keeps_other_text_away_from_the_words():
    box = [[[0.4, 0.45], [0.6, 0.45], [0.6, 0.55], [0.4, 0.55]]]
    m = text_mask(box, 512, 512, (512, 512), 0.25)
    assert set(m.unique().tolist()) == {0.0, 0.25, 1.0} and m[32, 32] == 1 and m[32 - 7, 32] == 0.25 and m[2, 2] == 0
    assert torch.equal(m == 1, text_mask(box, 512, 512, (512, 512)) == 1)  # yazının kendisi değişmez
    x0, eps, sigma, base = torch.randn(1, 16, 64, 64), torch.randn(1, 16, 64, 64), torch.tensor([0.5]), torch.zeros(1, 16, 64, 64)
    out, base_only = torch.nn.Parameter(torch.ones(1, 16, 64, 64)), []

    def model(x, t, text, return_dict):
        return ([-v.unsqueeze(1) for v in (base if base_only else out)],)

    @contextmanager
    def teacher():
        base_only.append(1)
        yield
        base_only.clear()

    grads = []
    for x in (x0, x0 + 5):
        out.grad = None
        anchored_loss(model, teacher, x, eps, sigma, [None], [None], torch.float32, m[None], 4.0, 8.0).sum().backward()
        grads.append(out.grad.clone())
    assert torch.equal((grads[0] != grads[1]).any(dim=1)[0], m > 0)  # çevre de görselden öğrenilir, gerisi yalnız taban modelden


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
    m = text_mask([[[0.4, 0.1], [0.6, 0.1], [0.6, 0.4], [0.4, 0.4]]], 1200, 600, (512, 512))
    w = text_weight(m, 4.0)
    assert set(m.unique().tolist()) == {0.0, 1.0} and text_weight(m, 1.0).unique().tolist() == [1.0]
    only = text_weight(m, 1e6)  # doğrulamada "yalnız harfler"
    assert only[m == 0].max() < 1e-4 and only.mean().item() == pytest.approx(1)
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


def test_score_filter_and_topic_balance(ds, tmp_path):
    rows, d = ds.rows, ds.cfg.data
    low, rare = {r.id for r in rows[::3]}, {r.id for r in rows if r.source == "bol" and int(r.id.split(":")[1]) % 9 == 1}
    everything = [{**asdict(r), "tr": ["Nadir konu"] if r.id in rare else r.tr} for r in rows]
    Path(d.manifest).write_text("".join(json.dumps(r) + "\n" for r in everything))
    d.scores = str(tmp_path / "puan.jsonl")
    Path(d.scores).write_text("".join(json.dumps({"id": r.id, "begeni": 4.0 if r.id in low else 6.0}) + "\n" for r in rows))

    def share():
        x = LatentDataset(ds.cfg, "train")
        n = [x.rows[i].id in rare for b in BucketSampler(x, 4, 1500, seed=1) for i, _ in b if x.rows[i].source == "bol"]
        return sum(n) / len(n)

    before = share()
    d.balance = ["bol"]
    assert 0 < before and 1.5 * before < share() < 0.5
    d.balance = []
    d.min_score = {"bol": 5.0}
    kept = {r.id for r in LatentDataset(ds.cfg, "train").rows}
    assert kept == {r.id for r in rows if r.source != "bol" or r.id not in low}


def test_short_pairs_are_text_only(ds, tmp_path):
    d = ds.cfg.data
    d.kisa, d.kisa_file = 0.5, str(tmp_path / "k.jsonl")
    Path(d.kisa_file).write_text(json.dumps({"tr": "Kasede taze çilek", "en": "Fresh strawberries in a bowl"}) + "\n", encoding="utf-8")
    d.kisa_size = 512
    got = [LatentDataset(ds.cfg, "train")[(0, s)] for s in range(200)]
    short = [x for x in got if x["source"] == "kisa"]
    assert 70 < len(short) < 130 and {x["ref"] for x in short} == {"Fresh strawberries in a bowl"}
    assert {x["caption"] for x in short} == {"Kasede taze çilek", "kasede taze çilek"}
    assert 0.6 < sum(x["z"].shape[1] <= 72 for x in short) / len(short) < 0.95
    assert all(x["z"].shape[0] == 16 and x["z"].shape[1] % 2 == x["z"].shape[2] % 2 == 0 for x in short)
    b = collate(short[:1])
    assert b["worse"][0] is None and b["neg"][0] is None
    d.kisa = 0.0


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
