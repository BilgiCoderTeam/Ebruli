<h1 align="center"><img src="docs/img/ebruli-baslik.png" alt="Ebruli" width="100%"></h1>

[![Denetim](https://github.com/zynordev/Ebruli/actions/workflows/ci.yml/badge.svg)](https://github.com/zynordev/Ebruli/actions/workflows/ci.yml)

**Ebruli, Türkiye'de [BilgiCoderTeam](https://bilgicoderteam.tr/)'in geliştirdiği, Türkçe yazıdan görsel üreten bir yapay zekâ modelidir.** [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image)'ın (6,15 milyar parametre, Apache 2.0) Türkçe için ince ayarı.

Hedef üç şey: Türkçeyi doğrudan anlamak, Türkiye'ye özgü konuları bilmek, görselin içine `ı ğ ş İ` harflerini doğru yazmak.

**Bildiğimiz kadarıyla Türkiye'de Türkçe için geliştirilen ilk ve tek büyük, genel amaçlı, açık görsel üretme modeli.** Görselin içine doğru Türkçe yazı yazmak için eğitildi. [Neye baktık?](docs/turkce-gorsel-modelleri.md)

*Ebruli is a Turkish text-to-image model developed in Türkiye: Turkish prompts, correct Turkish letters inside images, Turkish culture.*

<p align="center">
  <b>İş ortağımız</b><br><br>
  <a href="https://magibu.ai/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/magibu-koyu.webp"><img src="docs/img/magibu.webp" alt="Magibu" width="320"></picture></a>
</p>

![Vitrinde "Sıcacık Çörek" yazan bir dükkân: Z-Image ve Ebruli](docs/img/tweet/1-corek.png)

*Solda Z-Image, sağda **Ebruli 2.3.1***

![Kapağında "Ağaç yaşken eğilir" yazan bir kitap: Z-Image ve Ebruli](docs/img/tweet/2-kitap.png)

*Solda Z-Image, sağda **Ebruli 2.3.1***

!["Bir çift spor ayakkabı": Z-Image ve Ebruli](docs/img/tweet/3-ayakkabi.png)

*Solda Z-Image, sağda **Ebruli 2.3.1***

*Aynı istek, aynı tohum. Farkın en belirgin olduğu üç örnek seçildi; seçme yapılmamış bütün çizimler [Sonuçlar](#sonuçlar)'da.*

**En yeni sürüm: Ebruli 2.5.0** (29 Aralık 2026, [bütün sürümler](SURUMLER.md)). **Erken erişim olarak yayında: [huggingface.co/bilgicoderteam/Ebruli](https://huggingface.co/bilgicoderteam/Ebruli)**

| Hiç kullanılmamış 100 Türkçe yazı | Harfi harfine doğru |
|---|---|
| Z-Image, tek çizim | 23 |
| Ebruli, tek çizim | **73** |
| **Ebruli, yanlışını okuyup yeniden çizerek** | **92** |

![Z-Image ve Ebruli: Türkçe yazı karşılaştırması](docs/img/karsilastirma.png)

Başka Türkçe görsel modelleri var mı? [Baktıklarımız](docs/turkce-gorsel-modelleri.md).

İlk iki satırda aynı İngilizce tarif ve [harf ipucu](#sonuçlar); son satırda yalnız kısa Türkçe istek. İlk ikisini okuyucu modeller, sonuncuyu göz saydı. [Yöntem](docs/turkce-yazi-testi.md), [günlük](DEVLOG.md).

![Ebruli 2.5.0: 56 kısa Türkçe istek, seçme yok](docs/img/surum-2.5.0-56.webp)

*Ebruli 2.5.0, kısa Türkçe istekler, her istekten tek çizim, seçme yok. Simitçi arabası, el öpen çocuk ve boş kahvaltı sofrası gibi hatalar duruyor.*

| İş | Durum | Biter (TR) |
|---|---|---|
| Son eğitim: harfler, doğal görünüm, ikisi birlikte | **bitti** | 28 Aralık 05:21 |
| Harf sınavları, Z-Image ile 40 konu ve 12 yazı | **bitti** ([sonuçlar](#sonuçlar)) | 28 Aralık 14:27 |
| **2.4.0**, tercih eğitimi: model kendi çizdiği doğru ve yanlış yazılardan öğrendi | **bitti**: 28/45 → 34/45 | 28 Aralık 15:03 |
| Tercih eğitiminin ikinci turu | **bitti**: 61/90 → 63/90, fark şans olabilir, yeni sürüm sayılmadı | 28 Aralık 21:03 |
| Portre, günlük eşya, Türk kültürü ve renkler için eğitim | **bitti**, açık kazanç yok, alınmadı | 29 Aralık 02:43 |
| **2.5.0**, dil parçası: kısa Türkçe isteği anlama | **bitti** | 29 Aralık 10:29 |
| Son sınavlar | **bitti** | 29 Aralık 11:35 |
| Model kartı, çalıştırma kodu, [Hugging Face'te erken erişim](https://huggingface.co/bilgicoderteam/Ebruli) | **bitti** | 29 Aralık 20:40 |

**Belgeler:** [plan](PLAN.md) · [günlük](DEVLOG.md) · [sürümler](SURUMLER.md) · [Türkçe yazı testi](docs/turkce-yazi-testi.md) · [öteki Türkçe modeller](docs/turkce-gorsel-modelleri.md) · [Atölye](docs/atolye.md) · [dil dersleri](docs/dil-dersi.md) · [Ebruli-Edit](docs/ebruli-edit.md) · [Hugging Face paketi](hf/OKU.md)

**İçindekiler:** [Kısaca](#kısaca) · [Mimari](#mimari) · [Eğitim](#eğitim) · [Veri](#veri) · [Yardımcı modeller](#yardımcı-modeller) · [Sonuçlar](#sonuçlar) ·
[Öğrendiklerimiz](#öğrendiklerimiz) · [Altyapı](#altyapı) · [Kurulum ve kullanım](#kurulum-ve-kullanım) · [Yol haritası](#yol-haritası) · [Sık sorulanlar](#sık-sorulanlar) · [Lisans ve atıf](#lisans-ve-atıf)

## Kısaca

| | |
|---|---|
| Taban model | Z-Image, 6,15 milyar parametreli tek akışlı difüzyon transformer'ı |
| Yöntem | LoRA: r=64, 158,8 M eğitilen parametre (modelin %2,6'sı) |
| 1. aşama | 768 px, 4.500 adım, 36 bin görsel, L40S'te ~6 saat. **Bitti** |
| 2. aşama | 1024 px, 4.000 adım, 32 bin görsel. **Bitti** |
| Son eğitim | sıfırdan, yalnız açık lisanslı ve kendi görsellerimiz: 768 px'te harfler (4.900 adım) ve doğal görünüm (2.000 adım), ardından 1024 px'te ikisi birlikte (3.200 adım, iki kartla). **Bitti** |
| Tercih eğitimi | 1024 px, 162 istemden 241 doğru-yanlış çifti (Diffusion-DPO). **Bitti** |
| Kendi ürettiğimiz veri | 3.998 Blender sahnesi (son eğitimde ~14 bin), sınırsız düz yazı görseli, 5.822 kültür görseline Türkçe açıklama |
| Yardımcı modeller | istem genişletici (Bilge-9B üzerine), Türkçe harf okuyucu (PaddleOCR-VL üzerine, insanla %91,7 uyum) |
| Donanım | 1 × L40S 48 GB, Colab'dan A100, kısa süreliğine T4'ler |
| İş ortağımız | [Magibu](https://magibu.ai/). Kültür görsellerinin Türkçe açıklamalarını [Magibu Melez yazdı](#görsele-özgü-açıklamalar) |

Taban modelin metin kodlayıcısı çok dilli olduğu için basit Türkçe istemleri anlıyor. Üç eksiği var: görseldeki Türkçe yazı, Türk kültürü ve çekimli ya da yerel
sözcükler. Bu yüzden modeli baştan eğitmek yerine LoRA ile yalnız bu eksiklere çalışıyoruz.

![Dört istem: van kedisi, Van kedisi uzun tarif, kedi, İngilizce](docs/img/van-kedisi.webp)

***Ebruli 1.1.0**, aynı tohum. "van kedisi" yazınca minibüs çiziyor, "Van kedisi"ni tarif edince de kedi çizmiyor; "bir kedi" ya da İngilizce yazınca çiziyor.
Türkçe istemi görsel modeline ulaşmadan açıp netleştiren bir katman bu yüzden şart (bkz. [istem genişletici](#istem-genişletici)).*

## Mimari

### Görsel nasıl üretiliyor

```mermaid
flowchart LR
  A["Kısa istem<br/>'ebru lale'"] --> B["İstem genişletici<br/>Bilge-9B + LoRA<br/>(isteğe bağlı)"]
  B --> C["Metin kodlayıcı<br/>Qwen3-4B, dondurulmuş"]
  C --> D["Z-Image transformer<br/>6,15 B + Ebruli LoRA<br/>30 adım, CFG 4"]
  N["Rastgele gürültü"] --> D
  D --> E["VAE çözücü<br/>FLUX, 16 kanal"]
  E --> F["1024 px görsel"]
```

| Parça | Ayrıntı | Eğitiliyor mu |
|---|---|---|
| **Metin kodlayıcı** | Qwen3-4B. Sondan bir önceki katmanın çıktısı kullanılır (2560 boyut), en çok 512 token. bf16'da ~8 GB | Hayır |
| **Transformer** | 30 blok, 3840 boyut, 2×2 yama. Metin ve görsel aynı akıştan geçer. bf16'da 12,3 GB | Yalnız LoRA |
| **LoRA** | r=64, α=64, dropout 0,05. Dikkat (`to_q to_k to_v to_out`) ve besleme (`w1 w2 w3`) katmanlarının hepsinde. fp32 tutulur | **Evet** |
| **VAE** | FLUX'un VAE'si: 16 kanal, 8 kat küçültme. fp32 çalışır, bf16'da latentler %4 sapıyor | Hayır |

### Akış eşleştirme

Model, temiz görselle gürültü arasındaki düz yolun hızını öğrenir ([`flow.py`](src/ebruli/flow.py)):

```
x_σ   = (1 − σ)·x₀ + σ·ε            σ = 0 temiz görsel, σ = 1 saf gürültü
hedef = ε − x₀                       kayıp = ortalama kare hata
σ     = 6u / (1 + 5u)                u düzgün dağılır; kaydırma 6,0, taban modelin kendi ayarı
```

Z-Image'da modele giden zaman `1 − σ`, çıktının işareti de terstir. Biri yanlış olursa model hata vermeden bozulur; bu yüzden ayrı testi var.
σ değerleri adımın 8 örneğine katmanlı dağıtılır, kaybın gürültüsü azalır.

## Eğitim

```mermaid
flowchart LR
  K["Kaynaklar<br/>6 ayrı"] --> S["İndir, süz<br/>kopya ayıkla (dHash)"]
  S --> M["manifest.jsonl<br/>lisans, atıf, ayrım"]
  M --> V["VAE<br/>latent önbelleği"]
  M --> C["Açıklama seçimi<br/>TR, EN, kısa, boş"]
  V --> T["LoRA eğitimi<br/>L40S"]
  C --> T
  T --> E["EMA ağırlıkları<br/>best, last"]
```

| | 1. aşama | 2. aşama |
|---|---|---|
| Çözünürlük | 768 px | 1024 px |
| Adım × yığın | 4.500 × 8 (10.000'den erken kesildi) | 4.000 × 8 |
| Eğitim / doğrulama | 36.293 / 707 | 22.942 / 441 |
| Öğrenme hızı | 1e-4, 500 adım ısınma, kosinüs | 5e-5, 200 adım ısınma, kosinüs |
| Hız | 1,8 görsel/sn | 0,95 görsel/sn |
| Tepe bellek | 40,4 GB | 37,1 GB |
| Başlangıç | taban model | 1. aşamanın en iyisi |
| Ayar | [`lora_768.yaml`](configs/lora_768.yaml) | `lora_1024.yaml` ([PR #7](https://github.com/zynordev/Ebruli/pull/7)) |

Ortak ayarlar: AdamW 8 bit, ağırlık çürümesi 0,01, gradyan kırpma 1,0, EMA 0,999.

**48 GB'a nasıl sığıyor**

- Görseller VAE'den bir kez geçer, latentler diske yazılır. Eğitimde VAE yüklenmez.
- Metin GPU'da anında kodlanır. Böylece her seferinde farklı açıklama verilebilir ve diskte yüzlerce GB gömme tutulmaz.
- 8 görsel GPU'dan **tek tek** geçer, gradyan birikir. Yığın hâlinde geçince farklı uzunluktaki açıklamalar dikkat maskesi ister, maske de flash attention'ı kapatır.
- Transformer blokları `torch.compile` ile derlenir. Neyin bellekte tutulacağını `activation_memory_budget` seçer.

| 1024 px'te ölçülen | Görsel/sn | Tepe bellek |
|---|---|---|
| 4'lü yığın, tam checkpointing (ilk sürüm) | 0,30 | 34,2 GB |
| tek tek | 0,47 | 24,9 GB |
| tek tek + derleme, pay 0,2 | 0,91 | 30,8 GB |
| **tek tek + derleme, pay 0,4** | **0,97** | **37,0 GB** |

**Ezberlemeye karşı**

- Aynı görsel her seferinde aynı cümleyle gelmez: %10 boş, %15 İngilizce, uzun açıklamaların %30'u kısaltılmış, kalanı Türkçe.
- Kaynakların payı sabittir. Az görselli bir kaynak eğitimi doldurmaz.
- Kopyalar kaynaklar arasında da ayıklanır (dHash, en çok 3 bit fark).
- Değişmez %2 doğrulama kümesi. Aynı yazıyı taşıyan görseller aynı tarafa düşer.
- Doğrulama her seferinde aynı örnek, aynı gürültü ve aynı σ ile, EMA ağırlıklarıyla ölçülür. 6 ölçüm iyileşme olmazsa eğitim durur.

En-boy oranı 1:2 ile 2:1 arasındaki görseller kendi kovasında eğitilir, kare kesilmez. Eğitim yarıda kalırsa aynı komutla kaldığı adımdan ve aynı veri sırasıyla sürer.

## Veri

| Kaynak | Ne | 1. aşama payı | 2. aşama payı (görsel) | Lisans |
|---|---|---|---|---|
| `pd12m_tr` | [PD12M](https://huggingface.co/datasets/Spawning/PD12M), [Türkçe çevirisi](https://huggingface.co/datasets/umarigan/PD12M-Turkish) | %58 | %44 (9.000) | görseller kamu malı / CC0 |
| `itu_long` | [ayrıntılı Türkçe açıklamalar](https://huggingface.co/datasets/ituperceptron/image-captioning-turkish) | %16 | %12 (3.000) | açıklamalar Apache 2.0; **görseller SA-1B, araştırma için** |
| `commons`, `commons_ara` | Wikimedia'dan Türk kültürü: 40 kategori ve 99 aranan konu | %10 | %18 (5.414) | dosya başına CC0 / BY / BY-SA |
| `ebru` | 471 gerçek ebru | – | %4 | dosya başına |
| `text_tr` | düz zeminde Türkçe yazı | %16 | %6 (1.500) | bizim üretimimiz |
| `yazi_sahne` | Blender'da Türkçe yazılı sahneler | – | %16 (3.998) | bizim üretimimiz |

Her görselin lisansı, kaynağı ve atıfı manifest'te durur. `commercial_only: true` yalnız ticari kullanıma açıkça izin verenleri seçer.

### Türkçe yazı sahneleri

![Blender ile üretilen Türkçe yazı sahneleri](docs/img/yazi-sahneleri.webp)

Bir modele harf öğretmek için yazının **kesin doğru** olduğu görseller gerekir. Bunları Blender Cycles ile kendimiz üretiyoruz ([`text_scene.py`](src/ebruli/data/text_scene.py)):

- 13 sahne türü: ahşap tabela, kutu harf, neon, ışıklı kutu, sokak levhası, afiş, kitap kapağı, kupa, kavanoz etiketi, kara tahta, mermer kitabe, pankart, pasta.
- Yazılar kalıplardan üretilir: 3.998 sahnede 2.271 farklı yazı. Hazır liste kullanılsa model harfi değil o yazıyı ezberlerdi.
- Yalnız bütün Türkçe harfleri gerçekten çizen yazı tipleri kullanılır (82 dosya, denetimi kodda).
- Doku ve ışık [Poly Haven](https://polyhaven.com)'dan (CC0), yazı tipleri Google Fonts'tan (OFL). T4'te görsel başına ~3,3 saniye.
- Kendi sınavımızda sorulan 30 yazı eğitime girmez.

### Görsele özgü açıklamalar

Wikimedia görsellerinin açıklaması "cezve fotoğrafı" gibi kalıplardı. [Magibu Melez](https://huggingface.co/alibayram/magibu-melez-vllm-4bit)'i L40S'te çalıştırıp
5.885 görselin 5.822'sine (%99) o görsele özgü Türkçe açıklama yazdırdık. Hız 2,3 görsel/sn. Kod: [`caption.py`](src/ebruli/data/caption.py).

## Yardımcı modeller

### İstem genişletici

Kullanıcı "ebru lale" yazar, görsel modeli ise ayrıntılı tarif ister. Aradaki boşluğu `BILGEM-AI/Bilge-9B-base` üzerine eğittiğimiz küçük bir LoRA kapatıyor
([`prompt/`](src/ebruli/prompt)).

- **Veri:** uzun görsel açıklamaları {kısa istem, ayrıntılı tarif} çiftine çevrildi. 1. turda 3.819, 2. turda 10.418 çift.
- **Eğitim:** QLoRA, 4 bit nf4, r=16, tek T4'te. Kayıp yalnız ayrıntılı kısımdan. Tepe bellek 8,8 GB.
- **Güvence:** tırnak içindeki yazı harfi harfine korunmamışsa ya da konu kaybolmuşsa sonuç reddedilir. Üç denemede olmazsa kullanıcının istemi aynen kullanılır.

| Model | İlk denemede kullanılabilir | Tırnaklı yazı aynı |
|---|---|---|
| Eğitilmemiş Bilge-9B | 1 / 50 | 0 / 15 |
| 1. tur | 42 / 50 | 14 / 15 |
| **2. tur** ([PR #8](https://github.com/zynordev/Ebruli/pull/8)) | **44 / 50** | **15 / 15** |

Sınav: eğitimde olmayan [50 istem](configs/istem_50.txt). Görsel üretimine henüz bağlanmadı.

### Türkçe harf okuyucu

Modelin yazdığını ölçmek için görseldeki yazıyı **düzeltmeden** okuyan bir araç gerekir. Hazır modeller yetmedi. İnsan etiketli görsellerde uyumları:

| Okuyucu | İnsanla uyum |
|---|---|
| Magibu Melez | %68 (300 görsel) |
| PaddleOCR-VL-1.8 | %70 (382 görsel) |
| Gemini (veri setindeki hazır sonuç) | %93 |
| **Bizim okuyucu** | **%90,8** (1.055 görsel) |
| **İki okuyucumuz birlikte** | **%91,7** (1.055 görsel) |

Hazır modellerin biri "ı"yı "i" okuyor, öbürü yanlış yazılmış kelimeyi kafasından düzeltiyor. Bu yüzden PaddleOCR-VL (0,8 milyar parametre) üzerine kendi
okuyucumuzu eğittik ([PR #9](https://github.com/zynordev/Ebruli/pull/9)): LoRA r=16, 1.500 adım, iki T4'te farklı öğrenme hızıyla iki kopya.
Eğitim yazılarının bir kısmı **bilerek bozuk**: model tahmin etmeyi değil bakmayı öğreniyor.

Yanıldığında çoğunlukla doğru yazıyı kaçırıyor (77), yanlış yazıya nadiren "doğru" diyor (11). Yani ölçtüğümüz oranlar gerçekten biraz düşük çıkar, şişmez.

## Sonuçlar

### Son testler (28 Aralık 2026)

**1. Görülmemiş yazılar.** Eğitimde hiç geçmeyen yazılar; tahta tabela, beyaz zemin ve neon. 45 görsel, 1024 px, 30 adım, kendi okuyucumuzla. Tablodaki model: 2.2.0.

| İstek | Harfi harfine doğru |
|---|---|
| Türkçe | 16/45 (%36) |
| Türkçe + harf ipucu | 19/45 (%42) |
| İngilizce tarif | 21/45 (%47) |
| **İngilizce tarif + harf ipucu** | **28/45 (%62)**, ikinci kartta 29/45 (%64) |

*Harf ipucu:* isteğin sonuna yazının harfleri tek tek eklenir (`Letters of the text: Ç ö r e k.`). İngilizce tarifi de ipucunu da sistem ekleyecek; kullanıcı kısa Türkçe isteğini yazar.
Sonraki sürümler aynı 45 yazıda, aynı kartta: 2.2.0 29/45, 2.3.1 28/45, **2.4.0 34/45 (%76)**. 2.4.0'da 2.3.1'e göre 6 yazı düzeldi, hiçbiri bozulmadı.

**2. On iki yazı, Z-Image ile.** İkisine de aynı İngilizce tarif ve aynı harf ipucu. Gözle sayım: **Ebruli 2.3.1 8/12, Z-Image 4/12** (2.4.0 da 8/12). Seçme yok; her çiftin solu Z-Image, sağı Ebruli.

![On iki Türkçe yazı](docs/img/harf-12.webp)

*Solda Z-Image, sağda **Ebruli 2.3.1***

**3. Kırk genel konu, Z-Image ile.** Aynı kısa Türkçe istek ve tohum, seçme yok; solda Z-Image, sağda Ebruli 2.3.1.

![İlk 20 konu](docs/img/kalite-1.webp)

*Solda Z-Image, sağda **Ebruli 2.3.1***

![Son 20 konu](docs/img/kalite-2.webp)

*Solda Z-Image, sağda **Ebruli 2.3.1***

- **Ebruli'nin önde olduğu yer** Türkçe isteği anlamak: ayakkabı, atlar, su bardağı, motosiklet, samanyolu, taş köprü.
- **Geride olduğu yer:** yaşlı adam portresi eski fotoğrafa dönüyor, deniz feneri neredeyse yok, bazı renkler soluk.
- **İkisinin de yapamadığı:** kol saati, çilek, lavanta tarlası, tekir kedi.
- Tek tohum ve tek kişinin değerlendirmesi. Z-Image'a İngilizce yazılınca farkın bir kısmı kapanabilir; ölçülmedi.

**4. Görünümün gücü.** Doğal görünüm LoRA'sı tam güçte manzarayı karartıyordu; %35'e indirildi, harfler değişmedi ([karşılaştırma](docs/img/gorunum-gucu.webp)).

### Önceki aşamalar

![Solda eğitilmemiş Z-Image, sağda Ebruli 1.0.0](docs/img/karsilastirma.webp)

*Solda Z-Image, sağda **Ebruli 1.0.0***

Doğrulama kaybı, düşük olan iyi. İki aşama birbiriyle karşılaştırılamaz: çözünürlük, açıklamalar ve doğrulama kümesi farklı.

| 1. aşama, adım | Toplam | `pd12m_tr` | `itu_long` | `commons` | `text_tr` |
|---|---|---|---|---|---|
| 0 | 0,4075 | 0,4214 | 0,4367 | 0,3870 | 0,1926 |
| 2.000 | 0,3679 | 0,3870 | 0,4011 | 0,3502 | 0,0754 |
| **4.500** | **0,3642** | **0,3838** | **0,3970** | **0,3472** | **0,0665** |

| 2. aşama, adım | Toplam | `yazi_sahne` | `text_tr` | `ebru` |
|---|---|---|---|---|
| 0 | 0,3527 | 0,3070 | 0,0562 | 0,2990 |
| 500 | 0,3501 | 0,3010 | 0,0520 | 0,2987 |
| 1.000 | 0,3503 | 0,2985 | 0,0512 | 0,2979 |

**Harflerde durum.** Beş yazıyı büyütüp harf harf okuduk:

| İstenen | Taban | 1. aşama | 2. aşama, 1.000. adım |
|---|---|---|---|
| Çiğdem'in Fırını | Çiğdem'in Firini | **Çiğdem'in Fırını** ✓ | Çığdem'ın fırını |
| Işıltılı Günler | Işltili Ģünler | Işıltılı Ģünler | Işıltılı Ģünler |
| Işıklı Şehir | Işkli Şehir | Işikli Şehir | Işikli Şehir |
| Sığırcık Köyü | Sigircik Köọy | Siği cik köj… | Sigĭrcık köjy |
| Çığırtkan | ÇİRTKAN | Çiğrtkan | Çiğrtkan |

- **Düzelen:** İznik tabağı artık mavi-kırmızı, cezve gerçekten cezve, tabelalardaki uydurma alt yazılar kayboldu.
- **Düzelmeyen:** `ı / i` ayrımı, uzun ve az görülen kelimeler, ebru, semazen.
- Beş örnek karar için az; asıl ölçüm aşağıdaki sınav.

**Harf sınavı** ([`eval_text.py`](src/ebruli/eval_text.py)): taban, 1. aşama ve 2. aşama için 300'er görsel üretiliyor. 210 istem
[Dotting Test](https://huggingface.co/datasets/fge-auto/dotting-test)'ten, 90'ı eğitimde hiç geçmeyen kendi yazılarımızdan. Dotting'deki birkaç kelime eğitim verimizde geçtiği için asıl gösterge kendi listemiz. Tam doğruluk, harf doğruluğu ve `ı i ğ ş ç ö ü` ayrı sayılacak.

| Model başına 300 görsel | Taban | 1. aşama | 2. aşama |
|---|---|---|---|
| Harfi harfine doğru | 31 (%10) | 74 (%25) | **97 (%32)** |
| Kendi listemiz, eğitimde hiç geçmeyen yazılar (90) | 3 (%3) | 24 (%27) | **35 (%39)** |
| Dotting Test (210) | 28 (%13) | 50 (%24) | **62 (%30)** |
| Doğru harf | %83,5 | %88,1 | **%90,1** |
| `ı` doğru | %45 | %61 | **%71** |
| Yalnız tek harfi yanlış | 36 | 92 | 79 |

![Sınavdan sekiz doğru, dört hatalı örnek: solda Z-Image, sağda Ebruli](docs/img/son-sinav.webp)

*Aynı istek, aynı tohum; solda eğitilmemiş Z-Image, sağda **Ebruli 1.1.0**. Yazı düzelirken sahne sadeleşmiş: son eğitim bunu önlemek için taban modelin çizimine bağlandı.*

Tabana göre açık ilerleme var, ama üç yazıdan ikisinde hâlâ en az bir harf yanlış. Yanlışların beşte ikisinde (79/203) yalnız tek harf bozuk; en sık hata `ı` yerine `i`.
Bu modelin eğitim verisinde sonradan bulduğumuz bir hata vardı: yazılı görsellerin yarıya yakınında tariflerden birinin tırnağı silinmişti.
Son eğitim onarılmış veriyle yapılıyor ([DEVLOG](DEVLOG.md)).

## Öğrendiklerimiz

- **Neredeyse iyi bir modeli atıyorduk.** İstem modeli ilk sınavda 14/50 aldı. Neden, taban modelin varsayılan `repetition_penalty: 1.1` ayarıydı: istemdeki harfleri de
  cezalandırıp "Işıklı Köşk"ü "İşikli Konak" yapıyordu. Kapatınca aynı ağırlıklar 42/50 aldı.
- **`torch.compile` sessizce pes edebiliyor.** Aynı kod için en çok 8 sürüm tutuyor; aşılınca derlemesiz yola düşüp belleği taşırıyor. Sınırı yükselttik, aşılırsa artık hata veriyor.
- **Veriyi okumadan eğitme.** `itu_short` açıklamaları görseldeki yazıyı da çevirmişti: kolyede "FAITH", açıklamada "İNANÇ". Düzeltmek istediğimiz hatayı öğretecekti, çıkardık.
- **Doğru adla ara.** Wikimedia'da Türkçe adıyla 21 ebru vardı. Aynı sanat "marbled paper" altında türlerine ayrılmış duruyordu: 471 görsel.
- **Yazı tipi de yanlış yazabilir.** Küçük harfi büyük biçimde çizen yazı tiplerinde "i" noktasız görünüyordu. Artık her yazı tipi eğitimden önce denetleniyor.
- **JSON zorlamak metni bozabiliyor.** Açıklama yazan model, şema zorlanınca tırnaklı yazıda takıldı ve 60 görselin 18'i yarım kaldı. Düz iki satır istemek sorunu çözdü.
- **Z-Image T4'te simsiyah çıkıyordu.** Katmanların içindeki sayılar fp16'yı taşırıyor. Hemen ardından gelen normalleştirme ölçekten etkilenmediği için girişi küçültmek yetti: artık 1024 px görsel T4'te 3 dakika 14 saniyede çıkıyor.
- **Yazının doğru olup olmayacağı çizimin yarısında belli.** 30 adımın 15.sindeki ön izleme, 45 görselin 45'inde sonuçla aynı kararı verdi.
- **Dikkat maskesi pahalı.** Koşullu ve koşulsuz geçişi ayırınca maske kalktı, L40S'te adım başına süre 1,17 saniyeden 0,64'e indi.
- **Fazla "doğallık" zarar veriyor.** Gerçek fotoğraf görünümünü tam güçte öğretmek manzarayı soldurdu.
- **Canlı sunucuda toplu iş çalıştırma.** Veri üretimi, başka bir projemizin canlı model sunucusunu yavaşlattı (0,2 saniyeden 20 saniyeye). Birkaç dakikada fark edip ayrı, düşük öncelikli kopyaya taşıdık.

Tarih sırasıyla her deneme ve ölçüm [DEVLOG.md](DEVLOG.md)'de.

## Altyapı

```mermaid
flowchart TB
  PR["PR"] -->|"denetim yeşil + ekipten onay"| MAIN["main"]
  MAIN -->|"sunucuda iş yoksa"| L40S["L40S 48 GB<br/>eğitim, açıklama, örnekleme"]
  VDS["VDS<br/>zamanlayıcılar, izleme, veri"] --> L40S
  VDS --> T1["T4<br/>istem modeli"]
  VDS --> T2["T4<br/>harf okuyucu, sahneler"]
  VDS --> T3["T4<br/>harf okuyucu, sahneler"]
```

- **CI/CD:** her PR'da `ruff` ve `pytest` çalışır. Ekipten başka biri onaylarsa PR kendiliğinden `main`'e girer, sunucuda iş yoksa birkaç dakikada oraya geçer.
  Çalışan bir eğitimin kodu asla altından değişmez.
- **Kesintiye dayanıklılık:** T4 kutuları 30 dakikada bir uyuyor ve süreçler ölüyor. Bu yüzden her iş aynı komutla kaldığı yerden sürer.
- **İzleme:** eğitimin ilerlemesi üç dakikada bir herkese açık [bir özete](https://bilgeai.info.tr/ebruli.json) yazılır; yalnız sayılar.
- **Gizlilik:** anahtarlar depoda yok. Kutulara Hugging Face anahtarı değil, süreli indirme adresi gider.

## Kurulum ve kullanım

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -U uv && uv pip install -e ".[data,train,dev]"
pytest -q
```

Yazı görselleri için Türkçe harfleri tam `.ttf` dosyaları gerekir: `/usr/share/fonts`, `~/.fonts` ya da `data/fonts`.

```bash
ebruli collect pd12m_tr -n 40000   # kaynaklar: pd12m_tr itu_long itu_short commons text_tr yazi_sahne
ebruli report                      # ne toplandı, ne kadarı ticari kullanıma açık
ebruli latents                     # görselleri bir kez VAE'den geçir
ebruli train                       # 768 px; yarıda kalırsa aynı komut kaldığı yerden sürer
ebruli sample --lora outputs/lora-768/best --compare   # solda taban model, sağda Ebruli
```

Önce uçtan uca küçük deneme: `scripts/smoke.sh`. Eğitim için bf16 destekli bir CUDA kartı gerekir; ayarlar tek 48 GB kart (L40S) için ölçülerek seçildi.

| Yol | Görev |
|---|---|
| [`data/`](src/ebruli/data) | kaynaklar, toplama, kopya ayıklama, latent, yazı üretimi, açıklama yazma |
| [`flow.py`](src/ebruli/flow.py), [`train.py`](src/ebruli/train.py) | akış eşleştirme kaybı, LoRA eğitimi, doğrulama, EMA, sürdürme |
| [`sample.py`](src/ebruli/sample.py), [`eval_text.py`](src/ebruli/eval_text.py) | görsel üretme ve karşılaştırma, harf doğruluğu |
| [`prompt/`](src/ebruli/prompt) | istem genişleticinin verisi, eğitimi ve kullanımı |
| [`configs/`](configs), [`scripts/`](scripts) | aşama ayarları, sınav istemleri; eğitim ve kutu betikleri |

**Katkı:** dal açın, PR açın. Kurallar [AGENTS.md](AGENTS.md)'de, açık işler [docs/gorevler.md](docs/gorevler.md)'de. Kararların gerekçeleri [PLAN.md](PLAN.md)'de.

## Yol haritası

- [x] Altyapı, hız ölçümleri, testler
- [x] 1. aşama: 768 px
- [x] Kültür görsellerine Türkçe açıklama, yazı sahneleri, istem genişletici
- [x] 2. aşama: 1024 px
- [x] Harf okuyucu
- [x] Harf sınavı
- [x] Son eğitim: temiz lisans, 3 kat yazılı görsel, Türkçe tarifi taban modelin İngilizce cevabına yaklaştırma
- [x] Yeni modelin sınavı, Türkçe ve İngilizce tarifle
- [x] Tercih eğitimi ve sınavı (28 Aralık)
- [x] Portre, günlük eşya, Türk kültürü (28-29 Aralık; alınmadı)
- [x] Kısa Türkçe isteği anlama: dil parçası, 301 bin çift (29 Aralık)
- [ ] Çizen tarafın Türkçeyi çeviri adımı olmadan anlaması
- [x] Yanlış yazıyı yarıda fark edip yeniden çizme (kod hazır, 90 istemde denendi)
- [ ] İstem genişletici İngilizce tarif yazsın ve görsel üretimine bağlansın
- [ ] Model kartı ve yayın (31 Aralık - 1 Ocak, onayla)
- [ ] Tarayıcıdan deneme sayfası
- [ ] **Ebruli-Edit**: Türkçe komutla fotoğraf düzenleme ([plan](docs/ebruli-edit.md), yayından sonra)

## Sık sorulanlar

**Türkçe görsel üreten bir yapay zekâ var mı?** Ebruli bunun için geliştiriliyor. Bildiğimiz kadarıyla Türkiye'de Türkçe için yapılmış ilk büyük (6,15 milyar parametre) görsel üretme modeli. [Baktığımız yerler ve bulduğumuz öteki modeller](docs/turkce-gorsel-modelleri.md).

**Sıfırdan mı eğitildi?** Hayır, açık bir model olan Z-Image'ın üzerine eğitildi.

**Şimdi kullanabilir miyim?** Henüz değil. Yayınlandığında burada ve [ebruli.art](https://ebruli.art/)'ta yazacak.

**Ticari servislerden daha mı iyi?** Ölçmedik. Genel görsel kalitesinde önde olabilirler; karşılaştırmamız yalnız Z-Image ile.

## Lisans ve atıf

- **Kod:** henüz lisans seçilmedi.
- **Ağırlıklar:** 2.5.0 [Hugging Face'te](https://huggingface.co/bilgicoderteam/Ebruli), Ebruli Topluluk Lisansı 1.0 ile (ticari olmayan kullanım için ücretsiz). İlk iki aşamada araştırma amaçlı `itu_long` görselleri (SA-1B) vardı; son eğitim bunlar olmadan, sıfırdan yapıldı.
- **Bilge:** istem genişletici **Bilge ile geliştirilmiştir** ([lisans](https://bilge.gov.tr/license)).
- **İş ortağımız:** Ebruli'yi BilgiCoderTeam geliştiriyor, [Magibu](https://magibu.ai/) iş ortağımız. Magibu adı ve logosu Magibu'ya aittir.

Ebruli bağımsız bir çalışmadır; aşağıdaki projelerin hiçbirinin resmî ürünü değildir. Emekleri için teşekkürler:
[Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (Tongyi-MAI) ·
[PD12M](https://huggingface.co/datasets/Spawning/PD12M) (Spawning) ve [Türkçe çevirisi](https://huggingface.co/datasets/umarigan/PD12M-Turkish) (umarigan) ·
[image-captioning-turkish](https://huggingface.co/datasets/ituperceptron/image-captioning-turkish) (ituperceptron) ·
[Wikimedia Commons](https://commons.wikimedia.org) katkıcıları ·
[Magibu Melez](https://huggingface.co/alibayram/magibu-melez-vllm-4bit) ·
[Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) (BİLGEM) ·
[Kıvılcım-9B](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR) (merterbak) ·
[PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) (PaddlePaddle) ·
[Dotting Test](https://huggingface.co/datasets/fge-auto/dotting-test) (Fırat Gelbal, CC BY 4.0) ·
[Poly Haven](https://polyhaven.com) · [Google Fonts](https://fonts.google.com) · [Blender](https://www.blender.org)

---

<p align="center">
  <a href="https://bilgicoderteam.tr/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/bilgicoderteam-koyu.svg"><img src="docs/img/bilgicoderteam.svg" alt="BilgiCoderTeam" width="280"></picture></a>
  &emsp;&emsp;&emsp;
  <a href="https://magibu.ai/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/magibu-koyu.webp"><img src="docs/img/magibu.webp" alt="Magibu" width="320"></picture></a>
</p>

<p align="center"><a href="https://ebruli.art">ebruli.art</a> · <a href="mailto:iletisim@bilgicoderteam.tr">iletisim@bilgicoderteam.tr</a></p>
