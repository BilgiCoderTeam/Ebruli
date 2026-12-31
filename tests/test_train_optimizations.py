import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import save_file  # noqa: E402

from ebruli.config import Config  # noqa: E402
from ebruli.data.dataset import BucketSampler, LatentDataset  # noqa: E402
from ebruli.data.latents import latent_path  # noqa: E402
from ebruli.data.manifest import Record, append  # noqa: E402
from ebruli.model import TextEmbedCache, encode_text  # noqa: E402
from ebruli.train import Ema, lr_at, prune_checkpoints  # noqa: E402


def test_config_new_defaults_and_validation():
    c = Config().check()
    assert c.data.prefetch_factor == 2
    assert c.train.min_lr_ratio == 0.05
    assert c.train.max_consecutive_nonfinite == 10
    assert c.train.text_cache_size == 256
    assert c.train.cudnn_benchmark is True
    assert c.train.ema_loss_decay == 0.95

    bad = Config()
    bad.train.min_lr_ratio = 1.5
    with pytest.raises(ValueError, match="min_lr_ratio"):
        bad.check()

    bad = Config()
    bad.train.max_consecutive_nonfinite = 0
    with pytest.raises(ValueError, match="max_consecutive_nonfinite"):
        bad.check()

    bad = Config()
    bad.train.text_cache_size = -1
    with pytest.raises(ValueError, match="text_cache_size"):
        bad.check()

    bad = Config()
    bad.data.prefetch_factor = 0
    with pytest.raises(ValueError, match="prefetch_factor"):
        bad.check()

    bad = Config()
    bad.train.ema_loss_decay = 1.0
    with pytest.raises(ValueError, match="ema_loss_decay"):
        bad.check()

    bad = Config()
    bad.train.keep_checkpoints = -1
    with pytest.raises(ValueError, match="keep_checkpoints"):
        bad.check()


def test_lr_at_bounds_and_min_ratio():
    assert lr_at(0, 100, 10, 0.05) == pytest.approx(0.1)
    assert lr_at(9, 100, 10, 0.05) == pytest.approx(1.0)
    assert lr_at(10, 100, 0, 0.1) > 0.1
    assert lr_at(100, 100, 10, 0.1) == pytest.approx(0.1)
    assert lr_at(50, 10, 10, 0.2) == pytest.approx(0.2)


def test_text_embed_cache_lru():
    cache = TextEmbedCache(max_size=2)
    cache.put(("a", 64), torch.tensor([1.0]))
    cache.put(("b", 64), torch.tensor([2.0]))
    assert cache.get(("a", 64)) is not None  # "a" becomes MRU
    cache.put(("c", 64), torch.tensor([3.0]))  # evicts "b"
    assert cache.get(("b", 64)) is None
    assert cache.get(("a", 64)) is not None
    assert cache.get(("c", 64)) is not None
    assert len(cache) == 2
    assert cache.hits == 3
    assert cache.misses == 1


class _FakeTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return msgs[0]["content"]

    def __call__(self, texts, padding=True, truncation=True, max_length=64, padding_side="right", return_tensors="pt"):
        ids = torch.tensor([[len(t) + 1, 2] for t in texts], dtype=torch.long)
        mask = torch.tensor([[1, 1] for _ in texts], dtype=torch.long)

        class _B:
            def __init__(self, i, m):
                self.input_ids = i
                self.attention_mask = m

            def to(self, device):
                return self

        return _B(ids, mask)


class _FakeEnc:
    device = torch.device("cpu")

    def __init__(self):
        self.calls = 0

    def __call__(self, input_ids, attention_mask, use_cache=False):
        self.calls += 1
        h = input_ids.float().unsqueeze(-1).repeat(1, 1, 4)

        class _O:
            def __init__(self, x):
                self.last_hidden_state = x

        return _O(h)


def test_encode_text_uses_cache_and_dedups():
    tok, enc, cache = _FakeTok(), _FakeEnc(), TextEmbedCache(max_size=16)
    out1 = encode_text(tok, enc, ["", "merhaba", ""], 64, cache=cache)
    assert len(out1) == 3
    assert enc.calls == 1  # "" and "merhaba" encoded together once
    assert torch.equal(out1[0], out1[2])

    out2 = encode_text(tok, enc, [""], 64, cache=cache)
    assert enc.calls == 1  # fully served from cache
    assert torch.equal(out2[0], out1[0])
    assert cache.hits == 1


def test_prune_checkpoints(tmp_path):
    for step in (100, 200, 300, 400):
        (tmp_path / f"step-{step}").mkdir()
    (tmp_path / "best").mkdir()

    removed = prune_checkpoints(tmp_path, 2)
    assert [p.name for p in removed] == ["step-100", "step-200"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best", "step-300", "step-400"]

    removed_all = prune_checkpoints(tmp_path, 0)
    assert [p.name for p in removed_all] == ["step-300", "step-400"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best"]


def test_latent_dataset_preserves_fp16_dtype(tmp_path):
    cfg = Config()
    cfg.data.manifest = str(tmp_path / "m.jsonl")
    cfg.data.cache = str(tmp_path / "z")
    rs = []
    for i in range(60):
        rs.append(Record(f"src:{i}", "src", "x.jpg", 1024, 1024, ["Bir ev"]))
        p = latent_path(cfg, rs[-1].id)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_file({"z": torch.zeros(16, 128, 128, dtype=torch.float16)}, p)
    append(cfg.data.manifest, rs)
    ds = LatentDataset(cfg, "train")
    assert ds[(0, 0)]["z"].dtype == torch.float16

    with pytest.raises(ValueError, match="batch"):
        BucketSampler(ds, 0, 10, seed=1)
    assert len(BucketSampler(ds, 2, 5, seed=1, start=10)) == 0


def test_ema_update_and_swap():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    ema = Ema([p], decay=0.9)
    with torch.no_grad():
        p.copy_(torch.tensor([3.0, 6.0]))
    ema.update()
    # d = min(0.9, 2/11) = 2/11; shadow = 1 + (1 - 2/11)*(3 - 1)
    assert ema.shadow[0][0].item() == pytest.approx(1.0 + (9.0 / 11.0) * 2.0)
    before_p = p.detach().clone()
    before_s = ema.shadow[0].clone()
    ema.swap()
    assert torch.allclose(p.detach(), before_s)
    assert torch.allclose(ema.shadow[0], before_p)
