"""Z-Image'ın akış eşleştirmesi. Tanımlar diffusers'taki ZImagePipeline ve resmî LoRA betiğiyle aynıdır.

x_σ = (1-σ)·x0 + σ·ε     modele giden zaman = 1-σ     modelin çıktısı = x0-ε (yani hız, ters işaretli)
"""

from __future__ import annotations

import torch


def shift_sigma(u: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * u / (1 + (shift - 1) * u)


def sample_sigma(n: int, shift: float, mode: str = "uniform", generator: torch.Generator | None = None) -> torch.Tensor:
    if mode == "logit_normal":
        u = torch.sigmoid(torch.randn(n, generator=generator))
    else:
        # Katmanlı: yığındaki örnekler aralığa yayılır, kaybın gürültüsü azalır
        u = (torch.rand(n, generator=generator) + torch.randperm(n, generator=generator)) / n
    return shift_sigma(u, shift).clamp(1e-3, 1.0)


def flow_loss(transformer, x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor,
              text: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """Örnek başına MSE (float32)."""
    s = sigma.to(x0).view(-1, 1, 1, 1)
    noisy = ((1 - s) * x0 + s * noise).to(dtype)
    out = transformer(list(noisy.unsqueeze(2).unbind(0)), (1 - sigma).to(x0.device, dtype), text, return_dict=False)[0]
    pred = -torch.stack(list(out)).squeeze(2).float()
    return (pred - (noise - x0).float()).square().mean(dim=(1, 2, 3))
