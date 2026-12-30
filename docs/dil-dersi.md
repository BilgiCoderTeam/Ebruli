# Dil parçasının dersleri

Dil parçası, Z-Image'ın kendi metin kodlayıcısına (Qwen3-4B) takılan LoRA'dır: kısa Türkçe isteği İngilizce tarife çevirir. Kod `harf-ciftleri` dalında: `scripts/dil_egit.py`, `ad_ciftleri.py`, `sozcuk_ciftleri.py`. Hepsi yalnız metin; hiçbir kişinin görseli kullanılmaz.

| Ders | Ne öğretti | Sonuç |
|---|---|---|
| `dil` | PD12M açıklamaları ve Türkçe çevirileri, 6.000 adım | istek anlaşılmaya başladı |
| `dil2` | düzeltilmiş çeviriler | kültür bozuldu ("bayram" → Noel), alınmadı |
| **`dil3`** | kültür payı %40, 1.500 adım | **2.5.0'daki parça** |
| `dil4` | 2.578 bilinen kişinin adı ve işi, sıradan adlar | aşağıda, alınmadı |
| `dil5` | sözcükler, yazım hatası, meslek uydurmayan adlar | tek başına alınmadı: "mahalle bakkalı"nı kişi adı sandı |
| `dil6` | insan sözcükleri, daha çok kültür | geçersiz: sınav sözcükleri derse sızdı |
| `dil7` | Türkiye'nin 1.164 yeri, yemeği, çalgısı, hayvan ırkı (Wikidata) | tek başına alınmadı |
| **karışım** | %40 `dil3` + %30 `dil5` + %30 `dil7` | **2.6.0 adayı** |

## dil4: adı korudu, meslek uydurdu

Derste hiç geçmeyen kişi ve soyadlarıyla sınandı (adın harfi harfine kalması):

| | dil3 | dil4 |
|---|---|---|
| Bilinen kişi, 60 | 34 | **55** |
| "Demir Bey", "Ali Çelik" gibi, 20 | 18 | **20** |

"Zehra Güneş" artık ayçiçeği, "Zeki Çelik" çelik bina olmuyor. Ama tanımadığı kişilere meslek yazıyor: "Ali Demir çay içiyor" → futbolcu. Ders meslekleri de öğrettiği için boşluğu tahminle dolduruyor. **Alınmadı.**

## dil5: düzen

Başlangıç `dil3`, 5.000 adım, öğrenme hızı 8e-5. Karışım: %15 ad, %30 sözcük, kalanın %35'i yazı ve kültür, gerisi genel.

- **Adlar:** İş yalnız istekte yazıyorsa söylenir ("Barış Manço (Türk müzisyen)"); yoksa "a man" ya da "a woman". Siyasetçi, asker, din adamı ve suç kurbanları derste yok. Kaynak Wikidata (CC0).
- **Sözcükler:** Vikisözlük'ten 2.930 ad ([kaikki.org](https://kaikki.org), CC BY-SA). Yalnız İngilizcesi görsel açıklamalarında geçenler, yani çizilebilenler. Eldeki cümlelerde "bir vazo" yerine konur.
- **"Çiz":** "mızıkayı çiz" → "A harmonica". İstenen, kâğıttaki çizim değil nesnenin kendisidir.
- **Yazım hatası:** bir sözcükte harf düşer, ikilenir ya da yer değiştirir. Tırnaklı yazıya dokunulmaz.

**Sınav** (derse girmeyen): 80 ad, 150 sözcük, kullanıcı bildirimleri, 56 konu. Aynı istekler dersten önce ve sonra. Kültür konularında bozulma varsa alınmaz.

## Sonuç: parçaları karıştırmak, tek başına dersten iyi

Her ders bir şeyi öğretirken başka bir şeyi bozdu. Parçaların ağırlıkları paylarıyla toplanınca ([`dil_harman.py`](https://github.com/zynordev/Ebruli/blob/harf-ciftleri/scripts/dil_harman.py), eğitim gerekmez) kazançlar kaldı, bozulmaların çoğu gitti.

| Derste geçmeyen | 2.5.0 | `dil5` + `dil3`, yarı yarıya | `dil7` + `dil3` (%60, %40) | **Üçlü karışım** |
|---|---|---|---|---|
| Bilinen kişinin adı doğru, 60 | 30 | 52 | 50 | **52** |
| Sıradan ad soyad, 20 | 18 | 20 | 20 | **20** |
| Sözcük, 150 | 87 | 89 | 86 | **92** |
| Türkiye'den yer, yemek vb., 80 (yarısı yanlış yazılmış) | 17 | 12 | **22** | 18 |
| Tırnaktaki yazı aynen kaldı, 101 | 101 | 101 | 101 | 101 |

Karışım bu sınava bakılarak seçildi, sayılar biraz iyimser olabilir. Sözcük ve Türkiye farkı şans da olabilir.

![2.5.0 ve 2.6.0 adayı, 30 istek](img/aday-2.6.0-30.webp)

*14'ü kullanıcı bildirimi, 16'sı Türk kültürü. 30 adım, tohum 42, seçme yok. Adayda ayrıca yazısız isteklere "text, letters…" olumsuz istemi eklendi; farkın bir kısmı ondan. Gerçek kişi ve telifli karakter isteyen bildirimler çizilmedi.*

**Hâlâ yanlış:** yanlış yazılmış "Kapadoya", Galata Köprüsü (kuleyi çiziyor), dedeler, bayramda el öpme, gluteus maksimus, uzun kamu spotu. **Gerileyen:** Safranbolu evleri renksiz, anneanne resimden çıktı.

## Harf sınavı: yazılı isteklerde eski parça kalmalı

101 yazılı isteğin 73'ünde iki sürüm aynı tarifi veriyor, çizim de aynı. Tarifi değişen 27 yazı ikisiyle de çizildi (30 adım, tek çizim, yazı okuyan model saydı):

| | Harfi harfine doğru |
|---|---|
| 2.5.0'ın parçası (`dil3`) | **23 / 27** |
| Aday karışım | 16 / 27 |

Sekiz yazı bozuldu, biri düzeldi. Tarifler çok benzer ("wooden board" yerine "wooden sign"), farkın bir kısmı şans olabilir; ama risk almaya değmez.
**Karar önerisi:** tırnaklı yazı varsa `dil3`, yoksa karışım. Yazılı isteklerin çizimi 2.5.0 ile birebir aynı kalır, öteki kazançlar korunur.
