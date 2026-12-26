# Arayüz üretimi: araştırma notu

27 Aralık 2026. Hedef: Türkçe bir istekten ("hava durumu ekranı yap") tıklanabilir, tek dosyalık HTML sayfa. Henüz model eğitilmedi, hiçbir model bizim tarafımızdan ölçülmedi.

## Hazır açık modeller

| Model | Lisans | Not |
|---|---|---|
| [Qwen3.5-4B-Web-Designer](https://huggingface.co/banyohavlusu23/Qwen3.5-4B-Web-Designer-GGUF) | Apache 2.0 | Tek istekten tek HTML sayfa. 1.443 örnekle, 8 GB'lık dizüstü kartında eğitilmiş. Kendi ölçümlerinde çalışan sayfa oranı %35'ten %53'e çıkmış |
| [UIGEN-FX-4B](https://huggingface.co/Tesslate/UIGEN-FX-4B-Preview), [WEBGEN-4B](https://huggingface.co/Tesslate/WEBGEN-4B-Preview) | Apache 2.0 | Tesslate'in web modelleri |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Apache 2.0 | Genel amaçlı, görsel de okuyor. İkisi de T4 kutularında açılıyor |

## Veri kaynakları

| Kaynak | Lisans | Karar |
|---|---|---|
| [WebSight](https://huggingface.co/datasets/HuggingFaceM4/WebSight) | CC BY 4.0 | 1,9 milyon sayfa ve kodu. İngilizce, sade ve birbirine benzer |
| [arena-webdev-preferences](https://huggingface.co/datasets/lmarena-ai/arena-webdev-preferences) | CC BY 4.0 | Gerçek kullanıcı istekleri |
| magicui, motion-primitives, uilayouts, animata | MIT | İnsan yapımı bileşenler |
| [CCORE-Web-Designs](https://huggingface.co/datasets/ccore/CCORE-Web-Designs) | MIT | 3.500 sayfa. Sayfaları neyin yazdığı kartta yok; netleşmeden kullanılmaz |

## Kurallar

- Telifli sitelerin ekran görüntüsü ya da kodu eğitime girmez.
- Kapalı modellerin çıktısından yapılmış setler kullanılmaz: kullanım koşulları bunu kısıtlıyor.
- Görselden geri bildirim alan yöntemler işe yarıyor: [WebGen-R1](https://arxiv.org/abs/2604.20398), [WebGen-Agent](https://arxiv.org/abs/2509.22644).
