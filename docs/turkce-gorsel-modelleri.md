# Türkçe görsel üreten yapay zekâ modelleri

**Bildiğimiz kadarıyla [Ebruli](../README.md), Türkiye'de Türkçe için yapılmış ilk büyük görsel üretme modeli** (6,15 milyar parametre; sıfırdan değil, Z-Image'ın ince ayarı). 28-29 Aralık 2026'da Hugging Face'te Türkçe etiketli ve adında "turkish" geçen görsel üretme modellerine, GitHub'a ve haberlere baktık. Bulduklarımız:

| Model | Boyut | Türkçe ile ilgisi | Görselde Türkçe yazı |
|---|---|---|---|
| [**Ebruli 2.5.0**](https://huggingface.co/bilgicoderteam/Ebruli) (BilgiCoderTeam) | 6 milyar, Z-Image üstüne ince ayar | Türkçe istek, görselde Türkçe yazı ve Türk kültürü için eğitildi | **73 / 100** |
| [MertLens](https://huggingface.co/mertturedu/mertlens) | Z-Image-Turbo ve FLUX.2 klein tabanlı | Türkçe etiketli, sentetik insan görselleri için; Apple bilgisayarlarda çalışır | denemedik |
| [Türkçe Mini Görsel Üretici](https://huggingface.co/zoaosoa/nekun) | ~3 milyon | Belirli bir Türkçe cümle kalıbından 128 piksellik basit sahne çizen deneme | denemedik |
| [BAAR5-IMG](https://huggingface.co/aixk/BAAR5-IMG-335M) | 335 milyon | Desteklediği 20 dilden biri Türkçe | denemedik |
| [AltDiffusion](https://arxiv.org/abs/2308.09991) | Stable Diffusion tabanlı | 18 dilde istek anlıyor, biri Türkçe | denemedik |
| [T-Shirt LoRA](https://huggingface.co/halilugur/tshirt_lora_v1) | Z-Image-Turbo eklentisi | Tişört baskısı için, Türkçe etiketli | denemedik |
| [Turkish clothing](https://huggingface.co/HoKa/woman-turkish-clothing) | FLUX.1 eklentisi | Türk kıyafetleri için | denemedik |

Türkçe istek kabul eden genel servisler (ChatGPT, Gemini, Midjourney gibi) burada yok, çünkü Türkçe için ayrıca yapılmadılar. Atladığımız bir model varsa [bildirin](https://github.com/zynordev/Ebruli/issues), ekleyelim.
