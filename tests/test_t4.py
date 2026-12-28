from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from ebruli.t4 import DOWN, GATE, make_fp16_safe, peek  # noqa: E402


def test_peek_sees_the_picture_the_path_is_heading_to():
    x0, eps, sg = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8), torch.tensor([1.0, 0.9, 0.6, 0.0])
    got, p = {}, SimpleNamespace(scheduler=SimpleNamespace(sigmas=sg))
    f = peek({1, 2}, lambda i, z: got.update({i: z}))
    for i in range(3):  # düz yol: v = ε − x₀
        s = sg[i + 1]
        f(p, i, None, {"latents": (1 - s) * x0 + s * eps})
    assert list(got) == [1, 2] and all(torch.allclose(z, x0, atol=1e-5) for z in got.values())


def test_scaling_does_not_change_the_result():
    """Küçük gerçek blokla: taşmayı önleyen ölçekler fp32'de sonucu değiştirmez."""
    pytest.importorskip("diffusers")
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

    torch.manual_seed(0)
    b = ZImageTransformerBlock(0, 64, 2, 2, 1e-5, True).eval()
    x, t, f = torch.randn(1, 16, 64) * 30, torch.randn(1, 256)[:, :64], None
    f = torch.polar(torch.ones(1, 16, 16), torch.randn(1, 16, 16))
    with torch.no_grad():
        a = b(x, None, f, t)
        assert make_fp16_safe(torch.nn.ModuleList([b])) == 1
        c = b(x, None, f, t)
    assert DOWN < 1 and GATE < 1 and torch.allclose(a, c, rtol=1e-3, atol=1e-3)
