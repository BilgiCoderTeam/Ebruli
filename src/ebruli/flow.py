"""Z-Image'ın akış eşleştirmesi. Tanımlar diffusers'taki ZImagePipeline ve resmî LoRA betiğiyle aynıdır.

x_σ = (1-σ)·x0 + σ·ε     modele giden zaman = 1-σ     modelin çıktısı = x0-ε (yani hız, ters işaretli)
"""

from __future__ import annotations

import torch


def shift_sigma(u: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * u / (1 + (shift - 1) * u)


def sample_u(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """0-1 arası, katmanlı: yığındaki örnekler aralığa yayılır, kaybın gürültüsü azalır."""
    return (torch.rand(n, generator=generator) + torch.randperm(n, generator=generator)) / n


def to_sigma(u: torch.Tensor, shift: float, mode: str = "uniform") -> torch.Tensor:
    """logit_normal ortaya toplar. Dikkat: uçları boşaltır; shift 6 ile σ<0,3'ün payı %6,7'den %0,4'e düşer."""
    if mode == "logit_normal":
        u = torch.sigmoid(torch.special.ndtri(u.double().clamp(1e-6, 1 - 1e-6))).float()
    return shift_sigma(u, shift).clamp(1e-3, 1.0)


def velocity(transformer, x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor,
             text: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """Modelin ε-x0 tahmini (float32)."""
    s = sigma.to(x0).view(-1, 1, 1, 1)
    noisy = ((1 - s) * x0 + s * noise).to(dtype)
    out = transformer(list(noisy.unsqueeze(2).unbind(0)), (1 - sigma).to(x0.device, dtype), text, return_dict=False)[0]
    return -torch.stack(list(out)).squeeze(2).float()


def flow_loss(transformer, x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor,
              text: list[torch.Tensor], dtype: torch.dtype, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Örnek başına MSE (float32). `weight`: (B, H, W), ortalaması 1."""
    e = (velocity(transformer, x0, noise, sigma, text, dtype) - (noise - x0).float()).square()
    return (e if weight is None else e * weight.to(e).unsqueeze(1)).mean(dim=(1, 2, 3))


def anchored_loss(transformer, teacher, x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor, text: list[torch.Tensor],
                  ref: list[torch.Tensor], dtype: torch.dtype, mask: torch.Tensor, boost: float, keep: float) -> torch.Tensor:
    """Yazı bölgesinde (`mask`, (B, H, W), 0-1) hedef görselin kendisi, dışında taban modelin cevabı.

    Blender sahneleri pürüzsüzdür: bütün görsel hedef alınınca model her şeyi pürüzsüz ve bulanık çizmeye başladı
    (ince ayrıntı 8,1 → 2,5; DEVLOG, 27 Aralık 2026). `boost`: yazı bölgesinin ağırlığı, `keep`: taban modele bağlılığın ağırlığı.
    """
    with torch.no_grad(), teacher():
        base = velocity(transformer, x0, noise, sigma, ref, dtype)
    v, m = velocity(transformer, x0, noise, sigma, text, dtype), mask.to(x0).float().unsqueeze(1)
    w = boost / (1 + (boost - 1) * m.mean(dim=(1, 2, 3), keepdim=True))
    return (w * m * (v - (noise - x0).float()).square() + keep * (1 - m) * (v - base).square()).mean(dim=(1, 2, 3))


def distill_loss(transformer, teacher, x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor,
                 text: list[torch.Tensor], ref: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """Hedef görselin kendisi değil, taban modelin `ref` (İngilizce tarif) cevabı.

    Türkçe tarif İngilizcesiyle aynı sonucu versin, taban modelin çizimi de bozulmasın diye. `teacher()`: LoRA'yı kapatan bağlam.
    """
    with torch.no_grad(), teacher():
        target = velocity(transformer, x0, noise, sigma, ref, dtype)
    return (velocity(transformer, x0, noise, sigma, text, dtype) - target).square().mean(dim=(1, 2, 3))
