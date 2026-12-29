# Türkçe görsel üreten yapay zekâ modelleri

**Bildiğimiz kadarıyla [Ebruli](../README.md), Türkiye'de Türkçe için yapılmış ilk büyük görsel üretme modeli** (6,15 milyar parametre; sıfırdan değil, Z-Image'ın ince ayarı). 28-29 Aralık 2026'da Hugging Face'te Türkçe etiketli ve adında "turkish" geçen görsel üretme modellerine, GitHub'a ve haberlere baktık. Bulduklarımız:

**Bildiğimiz kadarıyla Türkiye'de Türkçe için geliştirilen ilk ve tek büyük, genel amaçlı, açık görsel üretme modeli.** Görselin içine doğru Türkçe yazı yazmak için eğitildi.

![100 Türkçe yazıda harfi harfine doğru: Ebruli 73, Z-Image 23, AltDiffusion-m18 0](img/rakipler.png)

**Kısaca:** Türkçe istek anlayan başka çok dilli modeller var. Ama **görselin içine doğru Türkçe yazı yazmak için eğitildiğini belirten başka bir açık model bulamadık.** Ebruli'nin farkı bu.

| Model | Serbest Türkçe istek | Türkçe yazı için eğitim | Boy | Boyut | Lisans |
|---|:-:|:-:|:-:|---|---|
| [**Ebruli 2.5.0**](https://huggingface.co/bilgicoderteam/Ebruli) (BilgiCoderTeam) | ✅ | ✅ **73 / 100** | 1024 px | 6 milyar | ticari olmayan kullanım |
| [BAAR5-IMG](https://huggingface.co/aixk/BAAR5-IMG-335M) | ✅ 20 dilden biri | sayfasında geçmiyor | 512 px | 335 milyon | ticari olmayan kullanım |
| [AltDiffusion-m18](https://huggingface.co/BAAI/AltDiffusion-m18) | ✅ 18 dilden biri | sayfasında geçmiyor, **0 / 100** | 768 px | Stable Diffusion 2.1 tabanlı | etiketinde yazmıyor |
| [Türkçe Mini Görsel Üretici](https://huggingface.co/zoaosoa/nekun) | ❌ belirli bir cümle kalıbı | ❌ basit sahne çizer | 128 px | ~3 milyon | CC BY-NC 4.0 |
| [T-Shirt LoRA](https://huggingface.co/halilugur/tshirt_lora_v1) | örnekleri İngilizce | sayfasında geçmiyor | 1024 px | Z-Image-Turbo eklentisi | Apache 2.0 |
| [MertLens](https://huggingface.co/mertturedu/mertlens) | doğrulayamadık¹ | doğrulayamadık¹ | – | Z-Image-Turbo ve FLUX.2 klein | Apache 2.0 |

*¹ Sayfası izne bağlı. Etiketlerine göre Apple bilgisayarlarda sentetik insan görselleri üretiyor. Bilgiler 29 Aralık 2026'da modellerin kendi sayfalarından alındı; Türkçe Mini Görsel Üretici'nin ağırlıkları o gün yüklü değildi.*

Türkiye'den kapalı bir servis olan [Yaratgan](https://www.guncel-haber.com/post/yaratgan-yapay-zeka-tabanli-gorsel-uretim-motorunu-duyurdu) da görsel üretme modülü duyurdu. Hangi modele dayandığını bilmiyoruz ve ağırlıklarını bulamadık, bu yüzden "açık model" dedik.

Puanı olanlar aynı 100 yazıyla sınandı. AltDiffusion'a harf ipucu verince de, vermeyince de sonuç 0 çıktı; o model görsele yazı yazmak için yapılmadı. Ötekilere puan vermedik, çünkü çalıştırma koduna ya da ağırlıklarına ulaşamadık veya genel amaçlı değiller.

Türkçe istek kabul eden genel servisler (ChatGPT, Gemini, Midjourney gibi) burada yok, çünkü Türkçe için ayrıca yapılmadılar. Atladığımız bir model varsa [bildirin](https://github.com/zynordev/Ebruli/issues), ekleyelim.
