import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
peft = pytest.importorskip("peft")

from ebruli.config import LoraCfg  # noqa: E402
from ebruli.model import fuse, join  # noqa: E402


def tiny():
    torch.manual_seed(0)
    return diffusers.ZImageTransformer2DModel(dim=64, n_layers=1, n_refiner_layers=1, n_heads=2, n_kv_heads=2, cap_feat_dim=32,
                                              axes_dims=[8, 12, 12], axes_lens=[64, 64, 64]).eval().requires_grad_(False)


def with_lora(net, seed: int):
    net.add_adapter(peft.LoraConfig(r=4, lora_alpha=4, target_modules=LoraCfg().targets))
    torch.manual_seed(seed)
    for p in net.parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.1)
    return net


@torch.no_grad()
def run(net):
    g = torch.Generator().manual_seed(7)
    x, t = torch.randn(16, 1, 8, 8, generator=g), torch.randn(5, 32, generator=g)
    return net([x], torch.tensor([0.3]), [t], return_dict=False)[0][0]


def save(net, path):
    diffusers.ZImagePipeline.save_lora_weights(str(path), transformer_lora_layers=peft.utils.get_peft_model_state_dict(net))


def test_fused_look_stays_when_the_new_lora_is_off(tmp_path):
    """Önce görünüm (a) eritilir, üstüne harfler (b) eğitilir: b kapalıyken a kalmalı, ikisi birleşince tek LoRA aynı sonucu vermeli."""
    plain, a = run(tiny()), with_lora(tiny(), 1)
    save(a, tmp_path / "a")
    look = run(a)
    assert not torch.allclose(look, plain, atol=1e-3)
    net = tiny()
    fuse(net, str(tmp_path / "a"))
    assert not any("lora" in n for n, _ in net.named_parameters()) and torch.allclose(run(net), look, atol=1e-5)
    with_lora(net, 2)
    save(net, tmp_path / "b")
    both = run(net)
    for m in net.modules():
        if hasattr(m, "_disable_adapters"):
            m._disable_adapters = True
    assert torch.allclose(run(net), look, atol=1e-5) and not torch.allclose(both, look, atol=1e-3)
    join([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "ab"))
    one = tiny()
    one.load_lora_adapter(str(tmp_path / "ab"), weight_name="pytorch_lora_weights.safetensors")
    assert torch.allclose(run(one), both, atol=1e-5)
