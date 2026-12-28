"""Z-Image'ın akış eşleştirmesi. Tanımlar diffusers'taki ZImagePipeline ve resmî LoRA betiğiyle aynıdır.

x_σ = (1-σ)·x0 + σ·ε     modele giden zaman = 1-σ     modelin çıktısı = x0-ε (yani hız, ters işaretli)
"""

from __future__ import annotations

import math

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


def predict(transformer, noisy: torch.Tensor, sigma: torch.Tensor, text: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """Modelin x_σ'daki ε-x0 tahmini (float32)."""
    out = transformer(list(noisy.to(dtype).unsqueeze(2).unbind(0)), (1 - sigma).to(noisy.device, dtype), text, return_dict=False)[0]
    return -torch.stack(list(out)).squeeze(2).float()


def velocity(transformer, x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor,
             text: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    s = sigma.to(x0).view(-1, 1, 1, 1)
    return predict(transformer, (1 - s) * x0 + s * noise, sigma, text, dtype)


@torch.no_grad()
def rollout(transformer, teacher, noise: torch.Tensor, text: list[torch.Tensor], empty: list[torch.Tensor], end: float,
            shift: float, dtype: torch.dtype, guidance: float = 4.0, steps: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Taban modelin kendi çiziminin başı: saf gürültüden u=`end`'e kadar Euler adımları (`steps`: bütün yolun adım sayısı).

    Sahnenin görünümü σ>0,9'da, modelin kendi yolunda belirlenir; görselden gürültüyle kurulan x_σ o yolu göstermez. Dönen: x_σ, σ.
    """
    s = shift_sigma(torch.linspace(1, end, math.ceil((1 - end) * steps) + 1), shift).to(noise)
    x = noise.float()
    with teacher():
        for a, b in zip(s[:-1], s[1:], strict=True):
            v = predict(transformer, x, a[None], text, dtype)
            x = x + (b - a) * (v + guidance * (v - predict(transformer, x, a[None], empty, dtype)))
    return x, s[-1:]


def match_loss(transformer, teacher, noisy: torch.Tensor, sigma: torch.Tensor, text: list[torch.Tensor], ref: list[torch.Tensor],
               dtype: torch.dtype) -> torch.Tensor:
    """Aynı x_σ'da öğrenci ile taban modelin farkı."""
    with torch.no_grad(), teacher():
        target = predict(transformer, noisy, sigma, ref, dtype)
    return (predict(transformer, noisy, sigma, text, dtype) - target).square().mean(dim=(1, 2, 3))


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
    Maskenin 0 ile 1 arasındaki yeri (yazının çevresi) de görselden, ama düşük ağırlıkla öğrenilir; taban model yalnız 0 olan yerdedir.
    """
    with torch.no_grad(), teacher():
        base = velocity(transformer, x0, noise, sigma, ref, dtype)
    return anchored(velocity(transformer, x0, noise, sigma, text, dtype), (noise - x0).float(), base, mask, boost, keep)


def anchored(v: torch.Tensor, goal: torch.Tensor, base: torch.Tensor, mask: torch.Tensor, boost: float, keep: float) -> torch.Tensor:
    m = mask.to(v).unsqueeze(1)
    w = boost / (1 + (boost - 1) * m.mean(dim=(1, 2, 3), keepdim=True))
    return (w * m * (v - goal).square() + keep * (m == 0) * (v - base).square()).mean(dim=(1, 2, 3))


def text_error(v: torch.Tensor, goal: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Yalnız yazının olduğu yerdeki ortalama kare hata, örnek başına."""
    m = (mask.to(v) == 1).float().unsqueeze(1)
    return ((v - goal).square() * m).sum(dim=(1, 2, 3)) / (m.sum(dim=(1, 2, 3)) * v.shape[1]).clamp(min=1)


def pull(gap: torch.Tensor, tau: float) -> torch.Tensor:
    """softplus(−fark/τ)·τ'nun türevi: model iki tarifi ne kadar karıştırıyorsa o kadar büyük (0-1)."""
    return torch.sigmoid(-gap / tau)


def distill_loss(transformer, teacher, x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor,
                 text: list[torch.Tensor], ref: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """Hedef görselin kendisi değil, taban modelin `ref` (İngilizce tarif) cevabı.

    Türkçe tarif İngilizcesiyle aynı sonucu versin, taban modelin çizimi de bozulmasın diye. `teacher()`: LoRA'yı kapatan bağlam.
    """
    s = sigma.to(x0).view(-1, 1, 1, 1)
    return match_loss(transformer, teacher, (1 - s) * x0 + s * noise, sigma, text, ref, dtype)
