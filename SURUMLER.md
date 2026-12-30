# Ebruli sürümleri

**Numara nasıl okunur:** `BÜYÜK.ORTA.KÜÇÜK`

- **BÜYÜK:** model sıfırdan yeniden eğitildi.
- **ORTA:** aynı modelin üstüne yeni bir eğitim eklendi.
- **KÜÇÜK:** eğitim yok, yalnız ayar değişti.

Bir sürüm numarası bir daha başka ağırlığa verilmez. Yayınlanan sürüm ayrıca belirtilir; yayınlanan sürüm: **2.5.0**, erken erişim, 29 Aralık 2026 ([Hugging Face](https://huggingface.co/bilgicoderteam/Ebruli)).

| Sürüm | Tarih (TR) | Ne değişti | Görülmemiş 90 yazı¹ | Görülmemiş 45 yazı² |
|---|---|---|---|---|
| 0 | – | eğitilmemiş Z-Image, başlangıç noktamız | %3 | – |
| **1.0.0** | 26 Aralık 2026, 15:30 | ilk Ebruli: 768 px, 4.500 adım | %27 | – |
| **1.1.0** | 27 Aralık, 03:43 | 1024 px, yazı sahneleri | %39 | – |
| **2.0.0** | 27 Aralık, 21:00 | sıfırdan, yalnız serbest lisanslı veri; önce harfler | – | – |
| **2.1.0** | 28 Aralık, 00:06 | gerçek fotoğraflarla doğal görünüm | – | – |
| **2.2.0** | 28 Aralık, 05:21 | harfler ve görünüm birlikte, 1024 px, iki kartla | %37 | 29/45 (%64) |
| **2.3.0** | 28 Aralık, 09:41 | harflere odaklı ek eğitim; kolay yazılarda 35/64 → 44/64 | – | – |
| **2.3.1** | 28 Aralık, 10:55 | görünüm gücü %100 → %35: manzara ve renkler canlandı | – | 28/45 (%62) |
| **2.4.0** | 28 Aralık, 14:14 | tercih eğitimi: model kendi doğru ve yanlış yazılarından öğrendi | – | **34/45 (%76)** |
| **2.5.0** | 29 Aralık, 11:35 | dil parçası: kısa Türkçe isteği modelin kendi metin kodlayıcısı İngilizceye döker. Çizen ağırlıklar 2.4.0 ile aynı | – | aynı |
| **2.6.0** ← en yeni | 30 Aralık, 12:13 | dil parçası: üç yeni dersin karışımı istekleri daha iyi anlar (bilinen adlar 30/60 → 52/60). Tırnaklı yazı istenince 2.5.0'ın dil parçası çalışır; yazı istenmeyince görselde yazı olmaması istenir. Çizen ağırlıklar aynı. Atölye ve Mihenk'te; Hugging Face'te değil | – | canlı hâliyle ölçülmedi |

¹ Türkçe istek, harf ipucu yok. ² İngilizce tarif ve harf ipucu, 1024 px, 30 adım, aynı kart ve tohum. İki sütun birbiriyle karşılaştırılamaz. 2.4.0 ikinci sütundaki yazılara bakılarak seçildi; 90 yazılık aynı sınavda 61 (%68), hiç kullanılmamış 100 yazıda 73. "–": ölçülmedi.

1.x sürümlerinin verisinde araştırma amaçlı görseller (SA-1B) vardı, bu yüzden yayınlanmazlar. 2.x baştan, bunlar olmadan eğitildi.

## Hangi sürüm hangi ağırlıklardan oluşur

Z-Image'ın (`04cc4abb`) üstüne eklenen LoRA'lar:

| Sürüm | LoRA'lar |
|---|---|
| 1.0.0 | `lora-768/best` |
| 1.1.0 | `lora-1024/last` |
| 2.0.0 | `son-768b/last` |
| 2.1.0 | `foto-768/last` + `son-768b/last` |
| 2.2.0 | `foto-768/last` + `son-1024/secilen` |
| 2.3.0 | `foto-768/last` + `son-1024b/secilen` |
| 2.3.1 | `foto-768/last` × 0,35 + `son-1024b/secilen` |
| 2.4.0 | `foto-768/last` × 0,35 + `son-1024b/secilen` + `tercih-1024/step-200` |
| 2.5.0 | 2.4.0 + metin kodlayıcıya `dil3/son` |
| 2.6.0 | 2.4.0 + metin kodlayıcıya `harmanu1` (0,4 `dil3` + 0,3 `dil5` + 0,3 `dil7`), tırnaklı yazıda `dil3/son` |

## Repodaki görseller hangi sürümle çizildi

| Sürüm | Görseller (`docs/img/`) |
|---|---|
| 1.0.0 | `karsilastirma` |
| 1.1.0 | `van-kedisi`, `son-sinav` |
| 2.2.0 | `son-model`, `t4-ilk` |
| 2.3.0 | `hizli-cizim`, `sabah-64`, `gorunum-gucu` (%35 sütunu 2.3.1) |
| 2.3.1 | `tweet/`, `harf-12`, `kalite-1`, `kalite-2` |
| 2.4.0 | `zor-9`, `zor/` |

Ayrıntılı günlük: [DEVLOG.md](DEVLOG.md)
