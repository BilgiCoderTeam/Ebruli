# Türkçe görsel üreten yapay zekâ modelleri

**Bildiğimiz kadarıyla [Ebruli](../README.md), Türkiye'de Türkçe için yapılmış ilk büyük görsel üretme modeli** (6,15 milyar parametre; sıfırdan değil, Z-Image'ın ince ayarı). 28 Aralık 2026'da Hugging Face'te Türkçe etiketli ve adında "turkish" geçen görsel üretme modellerine, GitHub'a ve haberlere baktık. Bulduklarımız:

| Model | Boyut | Türkçe ile ilgisi |
|---|---|---|
| [Ebruli](https://github.com/zynordev/Ebruli) (BilgiCoderTeam) | 6,15 milyar | Türkçe istek, görselde Türkçe yazı ve Türk kültürü için eğitiliyor. Henüz yayınlanmadı |
| [AltDiffusion](https://arxiv.org/abs/2308.09991) | Stable Diffusion tabanlı | Türkçenin de olduğu 18 dilde istek anlıyor |
| [BAAR5-IMG-335M](https://huggingface.co/aixk/BAAR5-IMG-335M) | 335 milyon | Desteklediği 20 dilden biri Türkçe. Ticari kullanıma kapalı |
| [T-Shirt LoRA v1](https://huggingface.co/halilugur/tshirt_lora_v1) | Z-Image-Turbo eklentisi | Tişört baskısı için, Türkçe etiketli |
| [Turkish clothing](https://huggingface.co/HoKa/woman-turkish-clothing) | FLUX.1 eklentisi | Türk kıyafetleri için |

Türkçe istek kabul eden genel servisler (ChatGPT, Gemini, Midjourney gibi) burada yok, çünkü Türkçe için ayrıca yapılmadılar. Atladığımız bir model varsa [bildirin](https://github.com/zynordev/Ebruli/issues), ekleyelim.
