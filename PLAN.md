# Plan

## Amaç

Z-Image'ı (**6B parametreli** tek akışlı difüzyon transformer'ı) Türkçe için ince ayarlamak.

26 Aralık 2026'daki denemede taban modelin **Türkçe istemleri zaten anladığı** görüldü: metin kodlayıcısı çok dilli Qwen3-4B.
Eksik olan yerler hedefimizdir:

| Konu | Taban modelin hatası (aynı tohum, 1024 px) |
|---|---|
| Görseldeki Türkçe yazı | "Işıklı Şehir" → "Işkli Şehir", "Fırını" → "Firini" |
| Türk kültürü | ebru yerine suya çizilmiş çiçek, cezve yerine çaydanlık |
| Ayrıntıya uyma | "mavi ve kırmızı" İznik tabağı yalnız kırmızı |

## Model

[Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) · Apache 2.0 · [makale](https://arxiv.org/abs/2511.22699) · revizyon `04cc4abb`

- Transformer 6B: 30 blok, 3840 boyut, bf16'da 12,3 GB. Metin: Qwen3 (gizli katman -2, 2560 boyut), ~8 GB. VAE: FLUX, 16 kanal, 8×.
- Damıtılmamış taban model: LoRA ve ince ayar için önerilen sürüm. `Z-Image-Turbo` damıtılmıştır, eğitim için uygun değil.
- Akış eşleştirme, `shift = 6.0`. Modele giden zaman `1-σ`, çıktı işareti ters (`flow.py`, testi var).

## Veri setleri

Lisans sütunu veri kartından alındı. **Kart lisansı görselin haklarını her zaman kapsamaz**; `commercial` alanı bu yüzden temkinlidir.

### Eğitim (kodda hazır)

| Kaynak | Büyüklük | Türkçe açıklama | Lisans | Not |
|---|---|---|---|---|
| [umarigan/PD12M-Turkish](https://huggingface.co/datasets/umarigan/PD12M-Turkish) | 12,2 M | makine çevirisi | CDLA-Permissive-2.0; görseller kamu malı / CC0 | **Ana kaynak.** Aslı: [Spawning/PD12M](https://huggingface.co/datasets/Spawning/PD12M) |
| [ituperceptron/image-captioning-turkish](https://huggingface.co/datasets/ituperceptron/image-captioning-turkish) | 1,05 M | gpt-4.1-mini, doğal ve ayrıntılı | Apache 2.0 (açıklama) | Yalnız uzun kısım kullanılıyor, görselleri SA-1B kimlikli (`sa_…`): araştırma için. Kısa kısım elendi (DEVLOG) |
| Wikimedia Commons (`commons`) | 40 kategori, ~4 bin | konu kalıbı | dosya başına CC0/BY/BY-SA | Türk kültürü. Atıf manifest'te saklanır |
| Sentetik Türkçe yazı (`text_tr`) | sınırsız | kesin doğru | bizim üretimimiz | `ı İ ğ ş` harflerini öğretir |

### Yedek ve ek kaynaklar

| Veri seti | Büyüklük | Not |
|---|---|---|
| [wikimedia/wit_base](https://huggingface.co/datasets/wikimedia/wit_base) | 6,5 M (Türkçe altkümesi süzülür) | CC BY-SA; Türkiye'ye özgü gerçek içerik. 300 GB, akışla süzülmeli. Sıradaki kaynak |
| [ozertuu/turkish-image-description](https://huggingface.co/collections/ozertuu/turkish-image-description) | 50 binlik parçalar | Çeviri; lisans belirtilmemiş, sorulmadan kullanılmaz |
| [ai-enthusiasm-community/CC3M-35L](https://huggingface.co/datasets/ai-enthusiasm-community/CC3M-35L) | 2,9 M | `caption_tr` var ama kısa ve çeviri; lisans belirtilmemiş |
| [umarigan/turkish_clip_dataset](https://huggingface.co/datasets/umarigan/turkish_clip_dataset_with_text_embeddings) | 410 bin | LAION kökenli, telifli görsel içerebilir |
| [alpsei/coco-2017-turkish-35k](https://huggingface.co/datasets/alpsei/coco-2017-turkish-35k) | 35 bin | COCO; görseller Flickr koşullarına bağlı |
| [atasoglu/flickr30k-turkish](https://huggingface.co/datasets/atasoglu/flickr30k-turkish) | 31 bin | NLLB çevirisi; Flickr görselleri |
| [neulab/CulturalGround](https://huggingface.co/datasets/neulab/CulturalGround) | 22 M soru | Türkiye dahil kültürel varlıklar; açıklama üretmek için konu listesi |
| [issai/DataFontID](https://huggingface.co/datasets/issai/DataFontID) | 1,2 M | Yazı şeritleri, Türkçe var; **CC BY-NC** |
| [esengul3/turkish-word-ocr](https://huggingface.co/datasets/esengul3/turkish-word-ocr) | 250 bin | 48 px yükseklik: eğitime küçük, 89 bin kelimelik listesi işe yarar |
| [EVREN kataloğu](https://huggingface.co/datasets/kenantabak/evren-turkish-computer-vision-316-datasets) | 328 set | Nesne tespiti; açıklama yok |

### Yalnız ölçüm (eğitime girmez)

| Veri seti | Ne ölçer |
|---|---|
| [fge-auto/dotting-test](https://huggingface.co/datasets/fge-auto/dotting-test) | Görselde Türkçe harf doğruluğu; başka modellerin sonuçları da içinde |
| [floschne/xm3600](https://huggingface.co/datasets/floschne/xm3600) | İnsan yazımı Türkçe açıklamalı 3600 görsel |
| [atasoglu/flickr8k-turkish](https://huggingface.co/datasets/atasoglu/flickr8k-turkish) (TasvirEt) | İnsan yazımı Türkçe açıklama, 8 bin |

### Elendi

- [yunusserhat/TurkishFoods-25](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25): 9 168 görselin hepsi 512 px'ten küçük çıktı. Türk yemekleri Commons'tan alınıyor.

## Ezberlemeye (overfitting) karşı

1. **Çok ve çeşitli veri:** 1. aşama 40 bin, disk büyürse 100 bin+. Örnek başına az tekrar.
2. Kopya ayıklama (dHash, ≤3 bit) kaynaklar arasında da çalışır.
3. Küçük kaynakların payı sınırlı (`weights`): 4 bin kültür görseli eğitimi doldurmaz.
4. Her adımda farklı açıklama: Türkçe / İngilizce / kısaltılmış / boş (%10).
5. Değişmez %2 doğrulama kümesi. Aynı cümleyi taşıyan yazı görselleri aynı tarafa düşer, sızıntı olmaz.
6. LoRA dropout, ağırlık çürümesi, EMA. Doğrulama kaybı 6 ölçüm iyileşmezse eğitim durur, en iyisi `best/` olur.

## Aşamalar

- [x] Altyapı, testler, L40S'te uçtan uca deneme
- [ ] **1. Veri** (toplanıyor, `scripts/collect_all.sh`)**:** `pd12m_tr` 26 bin, `itu_long` 4 bin, `commons` 3 bin, `text_tr` 4 bin
- [ ] Açıklama kalitesi: 200 örneği elle oku; PD12M çevirisi zayıfsa Türkçe bir VLM ile yeniden açıkla
- [ ] `commons` açıklamaları kalıptan ibaret: VLM ile görsele özgü açıklama (ezberlemenin en olası yeri burası)
- [ ] **2. Eğitim:** 768 px'te 10 bin adım (~12 saat), ardından 1024 px'te 4 bin adım (~9 saat). Ayarlar `configs/`
- [ ] **3. Ölçüm:** Dotting istemleriyle harf doğruluğu; 8 sabit istem yan yana; XM3600'de CLIP benzerliği
- [ ] Yazı verisini gerçekçi yap: tabela, afiş ve ürün üstünde yazı (düz zemin yetmez)
- [ ] LoRA yetmezse tam ince ayar: 6B için 48 GB sınırda, ayrı deneme ister

## Riskler

- **Disk:** 96 GB'ın ~50'si dolu. örnek başına görsel ~0,4 MB, 768 px latent ~0,3 MB, 1024 px latent ~0,5 MB. 40 bin örnek ancak sığar; 1024 aşamasından önce 768 latentleri silinmeli. 100 bin için en az 250 GB disk gerekir.
- **Lisans:** `itu_*` görselleri ticari kullanım için uygun olmayabilir. Ticari sürüm `commercial_only: true` ile eğitilir.
