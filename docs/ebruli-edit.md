# Ebruli-Edit: plan

Fotoğraf düzenleyen Ebruli. **Durum: plan, eğitime başlanmadı** (29 Aralık 2026). Süreler, L40S'te ölçtüğümüz eğitim hızlarından çıkarılmış tahminlerdir; ilk küçük denemeden sonra düzeltilecek.

## Ne yapacak?

| Aşama | Örnek | Eğitim gerekir mi? |
|---|---|---|
| **0. Bölge değiştirme** | Tabelanın üstünü boya, "Çiçekçi" yazdır | Hayır, bugünkü Ebruli ile |
| **0. Görselden görsel** | Fotoğrafı ver, "suluboya yap" | Hayır, bugünkü Ebruli ile |
| **1. Yazıyı sözle değiştirme** | "Tabeladaki yazıyı Çiçekçi yap" | Evet, ilk hedef |
| **2. Genel sözle düzenleme** | "Kediyi siyah yap", "arka planı kar yap" | Evet, sonraki hedef |

Komutlar Türkçe. Ölçü yalnız "istenen değişti mi" değil, **"gerisi aynı kaldı mı"**.

## Ad ve biçim

- Marka tek: **Ebruli**. Hugging Face'te yazıdan görsel üreten model **Ebruli**, düzenleyen model **Ebruli-Edit**.
- Aynı Z-Image'ın üstüne takılan **ayrı bir LoRA**. Ebruli'nin öğrendiği harfler bozulmaz, biri kötü çıkarsa öteki etkilenmez.
- Sürümleri ayrı yürür: Ebruli 2.x, Ebruli-Edit 1.0.0.
- Sitede tek kutu: yalnız yazı gelirse Ebruli, fotoğraf eklenirse Ebruli-Edit çalışır.

## Aşama 0: eğitimsiz olanlar

`diffusers`'ta `ZImageInpaintPipeline` ve `ZImageImg2ImgPipeline` var. Yapılacaklar:

1. `ebruli edit foto.jpg --maske maske.png "…"` ve `ebruli edit foto.jpg --guc 0.6 "…"` komutları.
2. Harf ipucu ve yarıda okuyup yeniden çizme (`sample.best_of`) burada da çalışsın.
3. Sınav: 30 fotoğraf, yazısı değişecek; okuyucu yazıyı, maske dışı piksel farkı gerisini ölçer.

Süre: yaklaşık bir saat kod ve ilk deneme. **Bu aşama yazı değiştirmede yeterince iyiyse 1. aşamanın önceliği düşer.**

## Aşama 1: "yazıyı şöyle yap"

**Model.** Giriş fotoğrafının latenti, çizilecek görselin yanına ek parça olarak verilir; model ikisine birden bakar. Kütüphanedeki `ZImageOmniPipeline` buna benziyor ama uygun ağırlığını yayınlanmış bulamadık, bu yüzden kendimiz ekleyeceğiz. Bir örnek kabaca iki kat yavaşlar.

**Veri.** Çoğunu kendimiz üretebiliriz, lisans sorunu yok:

| Kaynak | Nasıl | Hedef |
|---|---|---|
| Blender sahneleri (`data/text_scene.py`) | Aynı sahne, aynı ışık, iki farklı yazı: kusursuz önce/sonra çifti | 20-30 bin |
| Aynı sahnede renk, malzeme, ışık değişimi | "Tabelayı mavi yap" | 5-10 bin |
| Açık lisanslı gerçek fotoğraflar | Yazılı bölge 0. aşamayla değiştirilir, okuyucu doğrularsa alınır | 5 bin |
| Hiçbir şey değişmeyen çiftler | "Olduğu gibi bırak": gerisini korumayı öğretir | %5-10 |

Komutlar birçok farklı Türkçe söyleyişle yazılır ("yazıyı … yap", "… yazsın", "… olarak değiştir"). Kapalı modellerin çıktısı kullanılmaz.

**Eğitim ve karar noktası**

| Adım | Kart süresi | Devam koşulu |
|---|---|---|
| Küçük deneme, 512-768 px | 15-20 saat | 100 görülmemiş komutun en az 50'sinde yazı doğru, gerisi gözle aynı |
| Asıl eğitim, 1024 px | 3-7 gün | 0. aşamadan açıkça iyi |

Küçük deneme koşulu tutmazsa asıl eğitime geçilmez.

## Aşama 2: genel düzenleme

Lisansı açık ve kapalı modelle üretilmemiş önce/sonra veri kümeleri aranacak, komutlar Türkçeye çevrilecek. Seçenek olarak, düzenlemeyi zaten bilen açık bir modele yalnız Türkçeyi öğretmek de denenecek: [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) ve [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) (ikisinin sayfasında da Apache 2.0 yazıyor).

## Güvenlik

- Gerçek kişilerin yüzünü, bedenini ya da kıyafetini değiştirmek hedef değil; eğitim verisine girmez.
- Belge, kimlik, para ve resmî levha üzerinde yazı değiştirme verisi üretilmez.
- Çıktının dosya bilgisine "Ebruli-Edit ile düzenlendi" yazılması önerilir.

## Takvim

1. **Ebruli'nin yayını önce** (31 Aralık - 1 Ocak). Bu plan yayını geciktirmez.
2. Aşama 0: 29 Aralık'taki son sınavlardan sonra denenebilir. İyi çıkarsa yayına eklenir.
3. Aşama 1: Ocak 2027, uygun kart bulununca. Şimdiki büyük kart en geç 2 Ocak'ta kapanıyor.

## Açık sorular

- Ocak'ta hangi kart? Tahmini ihtiyaç toplam 4-8 gün.
- 0. aşama yazı değiştirmede ne kadar iyi? 1. aşamaya gerek olup olmadığını bu belirleyecek.
