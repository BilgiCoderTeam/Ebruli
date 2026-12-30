# Plan

## Amaç

Z-Image'ı (**6B parametreli** tek akışlı difüzyon transformer'ı) Türkçe için ince ayarlamak.

26 Aralık 2026'daki denemede taban modelin **Türkçe istemleri zaten anladığı** görüldü: metin kodlayıcısı çok dilli Qwen3-4B.
27 Aralık düzeltmesi: bu yalnız kolay sözcükler için doğru. "kedi" anlaşılıyor, "van kedisi" minibüs oluyor.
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

## Kararlar

| Karar | Neden |
|---|---|
| **LoRA** (r=64, ~159 M parametre, modelin %2,6'sı), tam ince ayar değil | Taban model Türkçeyi anlıyor; harf ve kültür eksiğini düzeltmek yeterli olabilir. 37 bin görsel tam ince ayar için az, ezberleme ve eski bilgiyi bozma riski yüksek. 6B'nin tamamı 48 GB'ta sınırda, denenmedi |
| Ürün: Hugging Face'te **açık model** | Halil'in kararı (26 Aralık). Yayın onun son onayıyla. `itu_*` görselleri araştırma için olduğundan serbest lisanslı sürüm ayrıca `commercial_only: true` ile eğitilmeli |
| İstem modeli **Bilge-9B-base'den doğrudan** eğitilir, sohbet modeli kullanılmaz | Halil'in kararı. 4 bit LoRA (r=16) T4'e sığıyor. "Bilge ile geliştirilmiştir" yazılır, adı "Bilge" ile başlayamaz |
| Kültür görsellerine açıklamayı **Magibu Melez** yazacak | [magibu-melez-vllm-4bit](https://huggingface.co/alibayram/magibu-melez-vllm-4bit) (`bb569212`): Türkçe, görsel okuyor, Apache 2.0, 21,7 GB. L40S'te kendimiz çalıştıracağız, API kullanılmayacak |
| Melez, 1. aşama eğitimden **sonra** kurulacak | Eğitim GPU'nun ~41 GB'ını kullanıyor; ikisi birlikte ne belleğe ne diske sığıyor |
| `itu_short` kullanılmıyor | Görseldeki yazıyı çevirmiş ("FAITH" → "İNANÇ"), telifli film kareleri var |

## Takvim: büyük kart en geç 2 Ocak'ta kapanıyor

Z-Image T4'te çalışmadığı için kart kapandıktan sonra ne eğitim ne de örnek görsel üretilebilir. Kart isteyen her iş önce biter.

| Gün | İş |
|---|---|
| 27 Aralık | harf sınavının tamamı; T4'lerde ek yazı sahneleri; asıl eğitimin verisi ve kodu (dal `son-egitim`) |
| 27-28 Aralık | **asıl eğitim**, yalnız serbest lisanslı görsellerle (`commercial_only: true`, `itu_long` yok), yazı payı %47: 768 px, ardından 1024 px (~20 saat). Düzeni ve gerekçesi DEVLOG'da |
| 28-29 Aralık | harf sınavı (aynı 300 istem ve İngilizceleri), konu sınavı (Türkçe konu adları, şıklı hakem), Türkçe anlama açığı; gerekirse kısa bir ek eğitim |
| 30 Aralık | son ölçüm, model kartının örnek görselleri, ağırlıkların yedeği |
| 31 Aralık - 1 Ocak | Halil'in onayıyla yayın |
| Kart kapandıktan sonra | istem genişletici ve deneme sayfası; ikisi de L40S istemez (T4 ve Hugging Face ZeroGPU) |

## Şimdi ve sırada (30 Aralık 2026, 13:30)

- [x] 2.6.0 Atölye'de ve Mihenk'te (Hugging Face'te 2.5.0; 2.6.0'ın 100 yazı ve 56 konu sınavı yapılmadı)
- [x] Mihenk'te "ebruli" düğmesi: herkese günde 5 çizim
- [x] Hugging Face'te tam model (`transformer/`, 6,15 milyar parametre): parametre filtresinde görünüyor
- [x] Kart nöbetçisi: boşta eğitim, istekte çizim ([docs/nobetci.md](docs/nobetci.md))
- [ ] Türkiye dersi (`turkiye-768`), kart boşalınca kendiliğinden başlar; ardından önce-sonra ve harf sınavı
- [ ] Fotoğrafa bakarak çizme ([docs/fotografa-bakma.md](docs/fotografa-bakma.md)): sıra için karar bekliyor
- [ ] Ebruli-Edit'e "dur, kaydet" özelliği: nöbetçiyle çalışması için şart (bugün 250 adımda bir kaydediyor)
- [ ] Karar: 2.6.0 Hugging Face'e konsun mu
- [ ] Kart kapanınca (en geç 2 Ocak) çizim nerede sürecek ([docs/kart-secenekleri.md](docs/kart-secenekleri.md))
- [ ] Android APK ve mağaza uygulamasına düğme
- [ ] Z-Image ile kör test; aynı 100 yazı FLUX ve Qwen-Image ile

## Aşamalar

- [x] Altyapı, testler, L40S'te uçtan uca deneme
- [x] **1. Veri:** 40 bin toplandı, 37 bini kullanılıyor (`pd12m_tr` 26 bin, `itu_long` 4 bin, `commons` 3 bin, `text_tr` 4 bin)
- [x] **2. Eğitim, 1. aşama:** 768 px, 4.500 adım (kazanç yavaşlayınca erken kesildi). `configs/lora_768.yaml`
- [x] Yan yana karşılaştırma (2.000. adım, DEVLOG): `ebruli sample --lora outputs/lora-768/best --compare`. Kabul ölçütü: "Işıklı", "Fırını", ebru, cezve, İznik
- [x] **3. Açıklama:** kültür ve ebru görsellerine (5.822) Melez ile görsele özgü Türkçe açıklama
  - Yer açma: 768 px latentleri ve ara kayıtlar silinir (`best/` ve `last/` kalır), `~/.cache/uv` temizlenir
  - Hugging Face girişi gerekli (model koşullu). Token depoya ya da sohbete yazılmaz
  - Önce 20 görsel: hız, bellek ve kalite ölçülür, elle okunur; sonra tamamı
  - Eski kalıp açıklama silinmez, yenisi başa eklenir
- [x] **İstem modeli, 1. tur:** 3.819 çift → Bilge-9B-base LoRA'sı. Sınavda 42/50 (eğitilmemiş hali 1/50)
- [x] **İstem modeli, 2. tur:** kültür çiftleri ve dolgu temizliği. Sınavda 44/50, tırnaklı yazı 15/15 (PR #8)
- [x] **Harf okuyucu:** insanla uyum %91,7 (sınır %90 idi); harf sınavı onunla yapılacak (PR #9)
- [x] **Yazı sahneleri** (T4'lerde): 3.998 gerçekçi Türkçe yazı görseli
- [x] **4. Eğitim, 2. aşama:** yeni açıklamalar ve yazı sahneleriyle 1024 px, 4 bin adım, ~10 saat. `configs/lora_1024.yaml`
- [ ] **5. Ölçüm:** harf doğruluğu, 210 Dotting istemi + kendi 90 istemimiz (görseller 2. aşama bitince kendiliğinden üretilir); XM3600'de CLIP benzerliği
- [ ] 200 örnekte açıklama okuma (PD12M çeviri kalitesi)

### Türkçe istemi anlama

- [ ] İstem genişletici **İngilizce** tarif versin, tırnaklı Türkçe yazı aynen kalsın ("van kedisi" → minibüs sorunu, DEVLOG 27 Aralık)
- [ ] Önce ölç: aynı 50 istem Türkçe ve İngilizce tarifle; konu doğru mu, harf doğruluğu düşüyor mu

### Yazı hâlâ yanlışsa, sırayla

1. Gerçekçi yazı verisi: tabela, afiş, ürün üstünde yazı (şu anki düz zemin yetmeyebilir) ve daha yüksek `text_tr` payı
2. Daha büyük LoRA (r=128)
3. Tam ince ayar: 100 binden fazla görsel ve en az 250 GB disk ister

## Sonraki fikirler

**Tasarım eklentisi.** Uygulama ekranı, web sayfası, afiş ve logo taslağı çizen ayrı bir LoRA; ana modele karıştırılmaz, üstüne takılır.
Ön koşul harf sorununun çözülmesi: arayüz küçük yazıyla doludur. Veri, kendi ürettiğimiz Türkçe arayüz tasarımları ve kamu malı afişler olur;
telifli tasarım siteleri kullanılmaz. Çıktı görseldir, kod değil: çalışan sayfa için Ebruli taslağı çizer, görsel okuyan bir dil modeli koda çevirir.

**Metin kodlayıcısını Bilge-9B ile değiştirmek (araştırma).** İkisi de Qwen3 mimarisi ama gizli boyut 2560 yerine 4096, kelime listesi farklı ve bellek ~8 yerine
~18 GB. Arada köprü katman eğitmek gerekir; öğrenene kadar model istemleri anlamaz. Türkçe zaten anlaşıldığı için kazanç belirsiz.

**Ali Bayram'ın Türkçe tokenizer çalışmaları** ([custom-embedder](https://github.com/malibayram/custom-embedder),
[transformer-cloner](https://github.com/malibayram/transformer-cloner)). İncelendi, şimdilik kullanılmıyor: Z-Image kendi kelime listesine bağlı, tokenizer
değişirse metin tarafı yeniden eğitilmeli. Kök-ek ayrımı görseldeki harf hatasını da çözmez, o iş harf düzeyinde bilgi ister. Yukarıdaki
kodlayıcı araştırması yapılırsa yeniden bakılacak.

## Riskler

- **Disk:** 96 GB'ın ~50'si dolu. örnek başına görsel ~0,4 MB, 768 px latent ~0,3 MB, 1024 px latent ~0,5 MB. 40 bin örnek ancak sığar; 1024 aşamasından önce 768 latentleri silinmeli. 100 bin için en az 250 GB disk gerekir.
- **Lisans:** `itu_*` görselleri ticari kullanım için uygun olmayabilir. Ticari sürüm `commercial_only: true` ile eğitilir.
