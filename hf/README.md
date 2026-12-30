---
license: other
license_name: ebruli-topluluk-lisansi-1.0
license_link: LICENSE.md
language:
- tr
- en
base_model: Tongyi-MAI/Z-Image
base_model_relation: adapter
library_name: diffusers
pipeline_tag: text-to-image
tags:
- turkish
- türkçe
- lora
- text-rendering
- z-image
- erken-erisim
---

![Ebruli](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/baslik.png)

# Ebruli 2.6.0 · Erken erişim

## 🇹🇷 Türkiye'de ilk ve tek¹

**Bildiğimiz kadarıyla Türkiye'de Türkçe için geliştirilen ilk ve tek büyük, genel amaçlı, açık görsel üretme modeli.** Görselin içine doğru Türkçe yazı yazmak için eğitildi.

**Ebruli, Türkçe yazıdan görsel üreten yapay zekâ modelidir.** Kısa, günlük Türkçe istekleri anlar ve görselin içine `ı İ ğ ş ç ö ü` harfleriyle yazı yazar. [BilgiCoderTeam](https://bilgicoderteam.tr) geliştiriyor, temel modeli açık lisanslı [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image)'dır (6 milyar parametre).

<sub>¹ 28-29 Aralık 2026'da Hugging Face, GitHub ve haberlerde yaptığımız aramaya göre. [Baktığımız modeller](#öteki-türkçe-görsel-modelleri)</sub>

> **Bu bir erken erişim sürümüdür.** Çalışıyor ama eksikleri var, [aşağıda](#bilinen-eksikler) açıkça yazıyoruz. Yanlış çıkan görselleri bize gönderirseniz sıradaki sürüm daha iyi olur: [Community](https://huggingface.co/bilgicoderteam/Ebruli/discussions) sekmesi ya da iletisim@bilgicoderteam.tr

🎨 [ebruli.art](https://ebruli.art) · 💻 [GitHub](https://github.com/zynordev/Ebruli) · 🇬🇧 [English](#english)

| | | |
|:-:|:-:|:-:|
| ![](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/kapadokya.jpg) | ![](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/yazi.jpg) | ![](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/safranbolu.jpg) |
| *Kapadokya'da balonlar* | *"Işıklar Lokantası" yazan tabela* | *Safranbolu evleri* |
| ![](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/iznik.jpg) | ![](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/tekir.jpg) | ![](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/tekneler.jpg) |
| *İznik çinisi tabak* | *Koltukta uyuyan tekir kedi* | *Balıkçı tekneleri* |

*Bu altı görsel 2.5.0 ile çizildi ve iyi çıkanlardan seçildi. Seçilmemiş 156 çizim [aşağıda](#seçilmemiş-çizimler).*

## 2.6.0'da ne değişti?

Kısa Türkçe istekleri daha iyi anlıyor. Çizen ağırlıklar 2.5.0 ile aynı, yenilenen yalnız **isteği anlayan parça**. Eğitimde görmediği örneklerle ölçtük:

| Doğru anlama | 2.5.0 | 2.6.0 |
|---|:-:|:-:|
| Bilinen adlar | 30 / 60 | **52 / 60** |
| Soyadlı kişi adları | 18 / 20 | **20 / 20** |
| Türkçe sözcükler | 87 / 150 | **92 / 150** |
| Türkiye'ye özgü şeyler | 17 / 80 | 18 / 80 |

- **Yazı:** Tırnak içinde yazı istenince 2.5.0'ın dil parçası çalışır, çünkü yenisi yazıyı daha çok bozuyordu. Bu isteklerde sonuç 2.5.0 ile aynı kalır.
- **Hâlâ zayıf:** Türkiye'ye özgü konularda neredeyse ilerleme yok. Sıradaki eğitim bunun için.
- Bu tablo yalnız anlamayı ölçer. 2.6.0'ın çizimleriyle büyük bir sınav henüz yapmadık; aşağıdaki seçilmemiş 56 çizim 2.5.0'dan.

## Türkçe yazı ne kadar doğru?

Modelin hiç görmediği 100 Türkçe yazıyla sınadık. Bir harf bile yanlışsa "yanlış" saydık.

![Z-Image ve Ebruli karşılaştırması: harfi harfine doğru yazı 23 ve 73, doğru ı 39 ve 92, doğru ğ 78 ve 98](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/karsilastirma.png)

| | Harfi harfine doğru |
|---|:-:|
| Z-Image, tek çizim | 23 / 100 |
| **Ebruli, tek çizim** | **73 / 100** |

Sınav 2.5.0 ile yapıldı; 2.6.0 aynı çizen ağırlıkları kullanıyor. İki satırda da istekler aynı: İngilizce tarif, yazı Türkçe, harfler ayrıca sayılmış, 30 adım. Sonucu yazı okuyan bir model saydı; bu tür sayımlar birkaç puan iyimser olabilir.

Grafikteki `ı` ve `ğ` oranları ayrı bir 90 isteklik sınavdan. O sınavın yarısına sürüm seçerken de bakmıştık, bu yüzden biraz iyimser olabilir.

Çizdiği yazıyı okuyup yanlışsa yeniden çizen tam sistemimiz 92'ye çıkıyor (gözle sayıldı). **O okuma adımı bu pakette yok.** Yazı yanlış çıkarsa başka bir `seed` ile yeniden deneyin. Yöntem: [Türkçe yazı testi](https://github.com/zynordev/Ebruli/blob/main/docs/turkce-yazi-testi.md).

## Öteki Türkçe görsel modelleri

**Türkiye'de geliştirilmiş, Ebruli ile aynı işi yapan başka bir açık model bulamadık.** 28-29 Aralık 2026'da Hugging Face'te Türkçe etiketli modellere, GitHub'a ve haberlere baktık. En yakın bulduklarımız:

![100 Türkçe yazıda harfi harfine doğru: Ebruli 73, Z-Image 23, AltDiffusion-m18 0](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/rakipler.png)

**Kısaca:** Türkçe istek anlayan başka çok dilli modeller var. Ama **görselin içine doğru Türkçe yazı yazmak için eğitildiğini belirten başka bir açık model bulamadık.** Ebruli'nin farkı bu.

| Model | Serbest Türkçe istek | Türkçe yazı için eğitim | Boy | Boyut | Lisans |
|---|:-:|:-:|:-:|---|---|
| **Ebruli** (BilgiCoderTeam) | ✅ | ✅ **73 / 100** | 1024 px | 6 milyar | ticari olmayan kullanım |
| [BAAR5-IMG](https://huggingface.co/aixk/BAAR5-IMG-335M) | ✅ 20 dilden biri | sayfasında geçmiyor | 512 px | 335 milyon | ticari olmayan kullanım |
| [AltDiffusion-m18](https://huggingface.co/BAAI/AltDiffusion-m18) | ✅ 18 dilden biri | sayfasında geçmiyor, **0 / 100** | 768 px | Stable Diffusion 2.1 tabanlı | etiketinde yazmıyor |
| [Türkçe Mini Görsel Üretici](https://huggingface.co/zoaosoa/nekun) | ❌ belirli bir cümle kalıbı | ❌ basit sahne çizer | 128 px | ~3 milyon | CC BY-NC 4.0 |
| [T-Shirt LoRA](https://huggingface.co/halilugur/tshirt_lora_v1) | örnekleri İngilizce | sayfasında geçmiyor | 1024 px | Z-Image-Turbo eklentisi | Apache 2.0 |
| [MertLens](https://huggingface.co/mertturedu/mertlens) | doğrulayamadık¹ | doğrulayamadık¹ | – | Z-Image-Turbo ve FLUX.2 klein | Apache 2.0 |

*¹ Sayfası izne bağlı. Etiketlerine göre Apple bilgisayarlarda sentetik insan görselleri üretiyor. Bilgiler 29 Aralık 2026'da modellerin kendi sayfalarından alındı; Türkçe Mini Görsel Üretici'nin ağırlıkları o gün yüklü değildi.*

Türkiye'den kapalı bir servis olan [Yaratgan](https://www.guncel-haber.com/post/yaratgan-yapay-zeka-tabanli-gorsel-uretim-motorunu-duyurdu) da görsel üretme modülü duyurdu. Hangi modele dayandığını bilmiyoruz ve ağırlıklarını bulamadık, bu yüzden "açık model" dedik.

Puanı olanlar aynı 100 yazıyla sınandı. AltDiffusion'a harf ipucu verince de, vermeyince de sonuç 0 çıktı; o model görsele yazı yazmak için yapılmadı. Ötekilere puan vermedik, çünkü çalıştırma koduna ya da ağırlıklarına ulaşamadık veya genel amaçlı değiller. ChatGPT, Gemini ve Midjourney gibi genel servisler Türkçe istek kabul ediyor; onları da ölçmedik, bu yüzden "onlardan iyiyiz" demiyoruz. Atladığımız bir model varsa [yazın](https://huggingface.co/bilgicoderteam/Ebruli/discussions), ekleyelim.

## Kullanım

bf16 destekli bir NVIDIA kartı gerekir (RTX 30 ve sonrası, L4, A100). Colab'ın ücretsiz T4'ü bu kodla çalışmaz. İlk çalıştırmada Z-Image da iner, yaklaşık 20 GB.

```bash
hf download bilgicoderteam/Ebruli --local-dir ebruli
cd ebruli
pip install -r requirements.txt
```

```python
from ebruli_pipeline import Ebruli

ebruli = Ebruli.from_pretrained(".")

gorsel, tarif = ebruli("Kapadokya'da balonlar", seed=1)
ebruli.kaydet(gorsel, "balonlar.png")
print(tarif)  # Ebruli'nin isteği nasıl anladığı

# Görselin içine yazı: tırnak içinde
gorsel, _ = ebruli('Kapağında "Ağaç Yaşken Eğilir" yazan kitap', seed=3)
```

| Ayar | Varsayılan | |
|---|---|---|
| `width`, `height` | 1024 | 16'nın katı. Dikey için 896 × 1152 |
| `steps` | 30 | 20 daha hızlı, yazıda biraz daha hatalı |
| `guidance` | 4.0 | isteğe bağlılık |
| `yorumla` | `True` | `False`: istek olduğu gibi kullanılır, kendi İngilizce tarifinizi yazıyorsanız |
| `uzak` | `""` | görselde istemedikleriniz |

| Bellek | Ölçülen tepe | 1024 px, 30 adım (L40S) |
|---|:-:|:-:|
| Kart 30 GB ve üstü | 25 GB | 25 sn |
| Daha küçük kart (parçalar sırayla girer, kendiliğinden seçilir) | **13 GB** | 38 sn |

<details><summary>Yalnız LoRA'yı diffusers ile kullanmak</summary>

Bu yolda kısa Türkçe isteği yorumlayan parça çalışmaz; ayrıntılı bir tarif yazın.

```python
import torch
from diffusers import ZImagePipeline

boru = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image", torch_dtype=torch.bfloat16).to("cuda")
boru.load_lora_weights("bilgicoderteam/Ebruli", weight_name="ebruli-2.5.0.safetensors")
gorsel = boru('A blue sign with the text "Işıklı Köşk". Letters of the text: I ş ı k l ı, K ö ş k.', num_inference_steps=30, guidance_scale=4.0).images[0]
```

</details>

## Nasıl çalışıyor?

1. **Anlama.** Z-Image'ın kendi metin kodlayıcısı (Qwen3-4B), eğittiğimiz küçük bir LoRA ile Türkçe isteği İngilizce tarife çevirir. Ayrı bir çeviri servisi yoktur, her şey sizin bilgisayarınızda çalışır.
2. **Harfler.** Tırnaktaki yazının harfleri tek tek tarife eklenir.
3. **Çizim.** Türkçe harfler ve doğal fotoğraf görünümü için eğitilmiş LoRA, Z-Image'ın üstünde çizer.

| Dosya | |
|---|---|
| `ebruli-2.5.0.safetensors` | görsel modelin LoRA'sı (2.6.0'da da bu kullanılır) |
| `transformer/` | aynı LoRA'nın Z-Image'a işlenmiş hâli: 6,15 milyar parametrelik tam görsel modeli (12,3 GB, bf16, diffusers düzeni). Dil parçasını içermez. `ebruli_pipeline.py` bunu indirmez |
| `ebruli-dil-2.6.0.safetensors` | isteği anlayan parça |
| `ebruli-dil-2.5.0.safetensors` | tırnak içinde yazı istenince çalışan parça |
| `ebruli_pipeline.py` | hepsini birlikte çalıştıran kod |

Önceki sürüm: `hf download bilgicoderteam/Ebruli --revision v2.5.0`

**Eğitim verisi:** [PD12M](https://huggingface.co/datasets/Spawning/PD12M)'den kamu malı fotoğraflar, Wikimedia Commons'tan CC0, BY ve BY-SA lisanslı görseller ve Blender'da kendi ürettiğimiz Türkçe yazılı sahneler. Eğitimin bütün günlüğü, işe yaramayan denemeler dahil, [GitHub'da](https://github.com/zynordev/Ebruli/blob/main/DEVLOG.md).

## Bilinen eksikler

- **İstenmeyen yazı:** İstekteki kelimeleri bazen görselin üstüne yazıyor. `yorumla=False` ile kendi tarifinizi yazmak azaltır.
- **Adlar:** Kişi ve yer adlarını bazen çeviriyor ya da bozuyor. 2.5.0, küçük harfle "barış manço" yazınca güvercin çizmişti. Baş harfleri büyük yazın, ne olduğunu ekleyin.
- **Yazım hataları:** "Kapadoya" gibi yanlış yazılmış kelimeleri başka bir şey sanabiliyor.
- **Türkiye'ye özgü bazı konular:** Serpme kahvaltı, simitçi arabası, Sivas kangalı ve zurna hâlâ zayıf.
- **Uzun ve ayrıntılı istekler:** Hangi rengin hangi eşyaya ait olduğunu karıştırabiliyor.
- **Yazı:** Dört yazıdan yaklaşık biri tek çizimde hatalı çıkıyor. Uzun cümleler ve küçük yazılar daha zor.

## Sorumlu kullanım

- Görseli paylaşırken **yapay zekâ ile üretildiğini belirtin.** `ebruli.kaydet` bu bilgiyi dosyanın içine de yazar.
- Bu pakette içerik süzgeci **yoktur.** İnsan geçen isteklerde açık giyimi azaltan bir ayar var, ama güvence değildir. Herkese açık bir hizmette kendi süzgecinizi kurun.
- Temel model dünyaca ünlü bazı kişileri tanıyor. Gerçek kişileri yanıltıcı ya da aşağılayıcı biçimde göstermek lisansa aykırıdır.

## Seçilmemiş çizimler

<details><summary>100 yazının tamamı (okuyup yeniden çizen tam sistem, 92 / 100)</summary>

![100 yazı](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/yazi-100.webp)

</details>

<details><summary>56 kısa Türkçe istek, her birinden tek çizim (2.5.0)</summary>

![56 istek](https://huggingface.co/bilgicoderteam/Ebruli/resolve/main/gorsel/secmesiz-56.webp)

</details>

## Lisans

[Ebruli Topluluk Lisansı 1.0](LICENSE.md). Ağırlıkları açık, ticari olmayan kullanım için ücretsiz.

- ✅ İndirebilir, değiştirebilir, üstüne eğitim yapabilir ve paylaşabilirsiniz.
- ✅ Ürettiğiniz görselleri ticari işlerde de kullanabilirsiniz, yapay zekâ ile üretildiğini belirterek.
- ❌ Modeli satamaz, ücretli bir üründe ya da API'de kullanamazsınız. Bunun için yazılı izin gerekir: iletisim@bilgicoderteam.tr
- 📛 Türettiğiniz modelin adı `Ebruli-` ile başlar ve sayfasında Ebruli ile geliştirildiği, resmî sürüm olmadığı yazar.

Z-Image ve Qwen3 kendi lisanslarıyla (Apache 2.0) gelir. Ebruli, Tongyi-MAI'nin resmî bir ürünü değildir.

## English

**Ebruli is a Turkish text-to-image model** by BilgiCoderTeam, a LoRA pair on top of [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image). One LoRA lets Z-Image's own text encoder understand short, everyday Turkish prompts; the other improves Turkish lettering inside images. **This is an early-access release** with known gaps.

- **Turkish text accuracy:** 100 unseen texts, single draw, exact match: Z-Image 23, **Ebruli 73** (counted by a reader model).
- **Other Turkish models:** as far as we know, Ebruli is the first and only large, general-purpose, open image generation model developed in Türkiye for Turkish (searched 28-29 December 2026). We found no directly comparable open model, and we have not benchmarked commercial services.
- **Hardware:** NVIDIA GPU with bf16. Measured peak 25 GB, or 13 GB with automatic offloading.
- **Quick start:** see the code above. Put the text you want in the image inside quotation marks.
- **New in 2.6.0:** better understanding of short Turkish prompts (known names 30/60 → 52/60). The drawing weights are unchanged; prompts with quoted text behave as in 2.5.0.
- **Known issues:** unwanted text in images, mistranslated names, typos, some Türkiye-specific subjects, colour binding in long prompts. No content filter is included.
- **License:** free for non-commercial use; generated images may be used commercially if disclosed as AI-generated; derivatives must be named `Ebruli-…`. See [LICENSE.md](LICENSE.md) (the Turkish text prevails).
