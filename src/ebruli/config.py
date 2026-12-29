"""YAML ayarı → denetlenmiş dataclass. Bilinmeyen anahtar hata verir: yazım yanlışı sessizce geçmesin."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class ModelCfg:
    id: str = "Tongyi-MAI/Z-Image"
    revision: str = "04cc4abb7c5069926f75c9bfde9ef43d49423021"  # ağırlıklar değişirse sonuç karşılaştırılamaz


@dataclass
class DataCfg:
    root: str = "data"
    manifest: str = "data/manifest.jsonl"
    captions: str = "data/captions.jsonl"  # sonradan yazılan açıklamalar (caption.py); yoksa manifest'tekiler
    english: str = "data/ingilizce.jsonl"  # sonradan yazılan İngilizce tarifler; tırnaklı yazı Türkçe kalır
    boxes: str = "data/yazi_yeri.jsonl"  # yazılı görsellerde yazının yeri (0-1 arası dörtgenler)
    cache: str = "data/latents"
    resolution: int = 1024  # bucket alanı: resolution²
    min_side: int = 512
    max_tokens: int = 512
    caption_dropout: float = 0.1  # koşulsuz örnek: CFG için gerekli, ezberlemeyi de azaltır
    english_prob: float = 0.15  # yalnız İngilizce tarifi olan görsellerde işler
    weights: dict[str, float] = field(default_factory=dict)  # kaynak → örnekleme ağırlığı
    limits: dict[str, int] = field(default_factory=dict)  # kaynak → en çok kaç görsel (kimlik özetine göre hep aynıları)
    commercial_only: bool = False
    spell: float = 0.0  # yazılı görsellerin bu kadarında tarifin sonuna yazının harfleri tek tek eklenir (dataset.spell)
    harf: float = 0.0  # örneklerin bu kadarı çalışırken üretilen harf çifti (data/harf.py)
    tercih: float = 0.0  # örneklerin bu kadarı tercih çifti (data/tercih.py): modelin kendi çizdiği doğru ve yanlış yazı
    tercih_dir: str = "outputs/tercih"
    kisa: float = 0.0  # örneklerin bu kadarı yalnız metin: kısa Türkçe istek, taban modelin İngilizcesine verdiği cevabı öğrenir (görsel gerekmez)
    kisa_size: int = 512  # ne çizileceği küçük boyda da öğrenilir, ~5 kat hızlı; beşte biri `resolution` boyunda kalır
    kisa_file: str = "data/kisa.jsonl"  # {"tr", "en"}
    harf_size: int = 1024  # harf çiftlerinin boyu: küçüğü hızlıdır, harfin öğrenilmesi için 1024 gerekmez
    textures: str = "data/sahne"  # harf çiftlerinin zemini: *_diff.jpg
    photos_only: bool = False  # PD12M'den yalnız renkli gerçek fotoğraflar (manifest.NOT_PHOTO)
    scores: str = "data/puan.jsonl"  # fotoğrafların beğeni puanı (id, begeni); min_score verilirse gerekli
    min_score: dict[str, float] = field(default_factory=dict)  # kaynak → bu puanın altındaki fotoğraf eğitime girmez
    balance: list[str] = field(default_factory=list)  # bu kaynaklarda konular (ilk tarif) dengelenir: payı sayısının karekökü kadar
    short_side: int = 0  # kısa kenarı bundan küçük görsel eğitime girmez: büyütülünce bulanıklık öğretir
    num_workers: int = 3


@dataclass
class LoraCfg:
    rank: int = 64
    alpha: int = 64
    dropout: float = 0.05
    targets: list[str] = field(
        default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"]
    )


@dataclass
class TrainCfg:
    output: str = "outputs/lora"
    seed: int = 42
    steps: int = 20_000
    batch_size: int = 8  # adım başına görsel; GPU'dan tek tek geçer (train.py), belleği artırmaz
    init_from: str = ""  # önceki aşamanın LoRA klasörü (ör. 768 px'ten 1024 px'e geçiş)
    fuse: str = ""  # taban modele eritilecek LoRA: "taban model" artık budur, distill ve anchor onun görünümünü korur
    lr: float = 1e-4
    warmup: int = 500
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    distill: list[str] = field(default_factory=list)  # bu kaynaklarda hedef görsel değil, taban modelin İngilizce tarife cevabıdır
    distill_weight: float = 4.0  # farkı gürültüsüzdür ve küçüktür: ağırlıksız kalırsa öteki kayıpların gürültüsünde kaybolur
    distill_shift: float | None = None  # bu kaynaklarda σ kayması; None: modelinki
    anchor: bool = False  # yazılı görselde yalnız yazı bölgesi veriden, gerisi ve ince ayrıntı taban modelden öğrenilir (flow.anchored_loss)
    anchor_text: float = 0.2  # bu σ'nın altında yazılı görselde her yer taban modelden
    anchor_photo: float = 0.5  # fotoğraflarda: konu ve biçim veriden, bu σ'nın altındaki doku taban modelden
    rollout: float = 0.0  # yazısız görsellerin bu kadarında x_σ görselden değil, taban modelin kendi çiziminin ilk adımlarından (flow.rollout)
    text_ring: float = 0.0  # bu σ'nın üstünde yazının hemen çevresi de görselden: fazladan yazı eklenmesin; altında doku taban modelden
    push: float = 0.0  # harf çiftinde yanlış tariften uzaklaşmanın ağırlığı
    prefer_tau: float = 0.002  # tercih çiftinde fark bundan büyükse öğrenilmiş sayılır (DPO'da 2/β)
    push_tau: float = 0.01  # iki tarifin hata farkı bundan büyükse öğrenilmiş sayılır
    text_boost: float = 1.0  # yazının olduğu yerin kayıptaki ağırlığı; ı'nın noktası görselin binde biridir, kayıpta görünmüyor
    detail: list[str] = field(default_factory=list)  # bu kaynaklarda σ, harfin belli olduğu orta-düşük gürültüye toplanır
    detail_shift: float = 3.0
    detail_share: float = 1.0  # bu kaynakların ne kadarı öyle; kalanı bütün σ'lara yayılır (σ>0,9: sahnenin görünümü orada belirlenir)
    timestep_sampling: str = "uniform"  # uniform | logit_normal
    shift: float | None = None  # None: modelin scheduler ayarı (Z-Image: 6.0)
    compile: bool = True  # False: derlemeden, tam gradient checkpointing ile (yavaş, az bellek)
    memory_budget: float = 0.4  # derleyicinin saklayacağı ara sonuç payı; 1 = en hızlı, en çok bellek
    share: str = ""  # bu kartın adı; verilirse eğitim başka kartlarla ortak yürür (ortak.py): `steps` hepsinin toplamıdır
    share_every: int = 50  # kaç adımda bir eşitlensin
    optimizer: str = "adamw8bit"  # adamw8bit | adamw
    ema_decay: float = 0.999
    log_every: int = 20
    val_every: int = 500
    val_samples: int = 256
    save_every: int = 1000
    keep_checkpoints: int = 3
    patience: int = 6  # doğrulama kaybı bu kadar ölçüm iyileşmezse dur


@dataclass
class Config:
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    lora: LoraCfg = field(default_factory=LoraCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    def check(self) -> Config:
        d, t = self.data, self.train
        if d.resolution % 64 or not 256 <= d.resolution <= 2048:
            raise ValueError("data.resolution 256-2048 arasında ve 64'ün katı olmalı")
        if not 0 <= d.caption_dropout < 1 or not 0 <= d.english_prob <= 1 or not 0 <= d.spell <= 1:
            raise ValueError("caption_dropout, english_prob ve spell 0-1 arasında olmalı")
        if t.timestep_sampling not in ("uniform", "logit_normal"):
            raise ValueError("timestep_sampling: uniform | logit_normal")
        if t.optimizer not in ("adamw8bit", "adamw"):
            raise ValueError("optimizer: adamw8bit | adamw")
        if t.text_boost < 1 or min(t.detail_shift, t.distill_shift or 1) <= 0:
            raise ValueError("text_boost en az 1, detail_shift ve distill_shift 0'dan büyük olmalı")
        if not 0 <= t.detail_share <= 1 or not 0 <= t.rollout <= 1:
            raise ValueError("detail_share ve rollout 0-1 arasında olmalı")
        if t.anchor and not t.distill:  # CFG farkı ~5 kat büyütür: yalnız koşullu dal kayarsa görünüm abartılır
            raise ValueError("anchor için distill kaynağı gerekli: boş istem de taban modele bağlı kalmalı")
        if not 0 <= t.memory_budget <= 1:
            raise ValueError("memory_budget 0-1 arasında olmalı")
        if min(t.batch_size, t.steps, self.lora.rank) < 1:
            raise ValueError("batch_size, steps ve rank en az 1 olmalı")
        return self


def _build(cls: type, raw: dict[str, Any], path: str = "") -> Any:
    hints = get_type_hints(cls)
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"bilinmeyen ayar: {', '.join(path + k for k in sorted(unknown))}")
    out = {}
    for k, v in raw.items():
        out[k] = _build(hints[k], v or {}, f"{path}{k}.") if is_dataclass(hints[k]) else v
    return cls(**out)


def load(path: str | Path) -> Config:
    return _build(Config, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).check()
