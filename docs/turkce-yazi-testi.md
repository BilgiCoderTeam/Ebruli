# Yapay zekâ görselde Türkçe harfleri doğru yazabiliyor mu?

**Türkçe için eğitilmemiş Z-Image'da çoğu zaman hayır; en çok `ı` harfinde yanılıyor.** Aynı 90 istekte Z-Image yazıların 19'unu (%21), Türkçe için eğittiğimiz [Ebruli](../README.md) 2.4.0 ise 61'ini (%68) harfi harfine doğru yazdı (28 Aralık 2026).

| Aynı 90 istek | Z-Image | Ebruli 2.4.0 |
|---|---|---|
| Harfi harfine doğru | 19 (%21) | **61 (%68)** |
| Doğru harf | %87,2 | **%98,3** |
| Doğru `ı` | %39 | **%92** |
| Doğru `ğ` | %78 | **%98** |
| Doğru `ö` | %95 | %95 |

## Nasıl ölçtük?

- Tahta tabela, beyaz zemin ve neon üzerinde 90 görsel. 30 ayrı yazının hiçbiri Ebruli'nin eğitiminde yok.
- İki modele de aynı İngilizce tarif ve yazının harflerini tek tek söyleyen aynı ipucu verildi. Aynı başlangıç gürültüsü, 30 adım, 1024 piksel. Her istekten tek çizim, seçme yok. Z-Image A100'de, Ebruli L40S'te çizdi.
- Yazıları Türkçe için eğittiğimiz iki okuyucu model okudu; insanla uyumları %91,7. Büyük-küçük harf farkı sayılmadı. Kod: [`eval_text.py`](../src/ebruli/eval_text.py).

## Bu test neyi göstermiyor?

- 2.4.0, isteklerin yarısına bakılarak seçildi: o yarıda 33/45, öteki yarıda 28/45.
- Ticari servisler (ChatGPT, Gemini, Midjourney, Ideogram, Recraft) denenmedi.
- Yalnız Türkçe istek verilince doğruluk düşüyor: 2.2.0'da 45 istekte 28'den 19'a.

## 90 sonucun tamamı

✓ harfi harfine doğru. Diğerlerinde okuyucunun gördüğü yazı.

| İstenen | Z-Image | Ebruli 2.4.0 |
|---|---|---|
| Kırmızı Şapka | `Kırmıizı Şapka` | ✓ |
| Kırmızı Şapka | `Kırmizi Şapka` | ✓ |
| Günübirlik Tur | `Günübirlik Tür` | ✓ |
| Yeğenim Ilgaz | ✓ | ✓ |
| Yeğenim Ilgaz | ✓ | ✓ |
| Sığırcık Köyü | `Sigirciük köyü` | ✓ |
| İğde Ağacı | `İğde Åğaci` | `İğde Ağaçı` |
| İğde Ağacı | `İğde Ağaci` | `İğde Ağaçı` |
| Şıngır mıngır | `Şingir mingir` | ✓ |
| Üşüyen Kardan Adam | ✓ | ✓ |
| Üşüyen Kardan Adam | ✓ | ✓ |
| Öğle Arası | `Öğle Arasi` | ✓ |
| Ağırbaşlı Öğütler | `Ağirbaşli Öğütler` | ✓ |
| Ağırbaşlı Öğütler | `Ağırbaşli Öğütler` | `Ağırbaşli Öğütler` |
| Çırağan Yokuşu | `Çiragan Yokuşu` | `Çıragan Yokuşu` |
| Isırgan Otu | `Isirgan Otu` | ✓ |
| Isırgan Otu | ✓ | ✓ |
| İçli İçli Ağlama | `İ çli İçli Içli A(u)üjja Äğlama` | `İçli İçi li Ağlama` |
| Yığınla Kitap | `Yiğinla Kitap` | ✓ |
| Yığınla Kitap | `Yiğinla Kitap` | ✓ |
| Kılçıksız Balık | `Kilçksaz Balik` | `Kılçksaız Balık` |
| Gıcır Gıcır | `Gicir Gicir` | ✓ |
| Gıcır Gıcır | `Gicir Gicir` | `Gıcır Gıcır GÜCİR` |
| Bölünmüş Yol | `Bölünmüş Yöl` | ✓ |
| Sıfır Atık | ✓ | ✓ |
| Sıfır Atık | ✓ | ✓ |
| Güçlü Kadınlar | `Güçlü Kaqın- lulyr KADINLAR` | ✓ |
| Işıltılı Günler | `Işiltili Günler` | ✓ |
| Işıltılı Günler | `Işiltili Günler` | ✓ |
| Rıhtım İstasyonu | `Rıhın Rihtim lıstuş Istasyonu"` | ✓ |
| Düğümlü İp | `Dügmlü Ip` | ✓ |
| Düğümlü İp | `Düğmlü İp` | ✓ |
| Ağız Tadı | `Ağiz Tadı` | ✓ |
| Çığırtkan | `Çijrtkan` | ✓ |
| Çığırtkan | `Çigirtkan` | `Çiğirtkan` |
| ÇIĞIRINDAN ÇIKTI | `ÇIIĞIRINDAN ÇIKTI'` | `ÇIĞIIRINDAN ÇIKTI` |
| İLK GÜNÜN IŞIĞI | ✓ | ✓ |
| İLK GÜNÜN IŞIĞI | ✓ | ✓ |
| Büyükşehir Belediyesi | `Büyäkişehir Büyäkşhir Betöhiyesi Glöıkijız Büyşökijehir Beledivesi` | ✓ |
| Hıçkırık | ✓ | ✓ |
| Hıçkırık | `Hiçkirik` | ✓ |
| Şöyle böyle | `Şöylë böyle` | `Şöyle böyle bye` |
| Iğdır'dan sevgiler | `Iğdir'dan sevgiler` | `Iğdrır'dan sevgiler` |
| Iğdır'dan sevgiler | `Iğdir'dan sevgiler` | `Iğdir'dan sevgiler` |
| Göğe bakalım | `Göge bakalim` | ✓ |
| Kırmızı Şapka | `Kırmiäzi Şapka` | ✓ |
| Günübirlik Tur | `Günübirlik Tür` | ✓ |
| Günübirlik Tur | ✓ | ✓ |
| Yeğenim Ilgaz | ✓ | ✓ |
| Sığırcık Köyü | `Sigiċircük Köyü` | ✓ |
| Sığırcık Köyü | `Sigrcik Köyü` | `Siğircik Köyü` |
| İğde Ağacı | `İğde Åğàci` | `İğde e Ağacı` |
| Şıngır mıngır | `Şingir mingir` | ✓ |
| Şıngır mıngır | ✓ | `Şıngır mingır` |
| Üşüyen Kardan Adam | `Üşüyen Kardan Kardan Adam` | ✓ |
| Öğle Arası | `Öğle Arasi` | ✓ |
| Öğle Arası | ✓ | ✓ |
| Ağırbaşlı Öğütler | `NÜI Ağirbaşli Öğütler` | ✓ |
| Çırağan Yokuşu | `Çirağan Yokuşu` | ✓ |
| Çırağan Yokuşu | `Çirağan Yokuşu` | ✓ |
| Isırgan Otu | `Isirgan Otu` | `Isırgan Otıu` |
| İçli İçli Ağlama | `İçli İçli Ğlama` | `İçli İçlii Ağlama Ağlama` |
| İçli İçli Ağlama | `İçli İçli Içli Ağlama` | ✓ |
| Yığınla Kitap | `Yiğinla Kitap` | `Yığnla Yığınla Kitap` |
| Kılçıksız Balık | `Kilçksaz Balik` | ✓ |
| Kılçıksız Balık | `Kilçksaz Balik` | `Kılıçıksuz Balık` |
| Gıcır Gıcır | `Gicif Gİİir` | `Gıçcır Gıcır` |
| Bölünmüş Yol | ✓ | ✓ |
| Bölünmüş Yol | ✓ | ✓ |
| Sıfır Atık | ✓ | ✓ |
| Güçlü Kadınlar | `GÜÇLÜ Kadınlar Kadinlar` | `Güçltü Kadınlar` |
| Güçlü Kadınlar | `Güçlü Kadinlar` | ✓ |
| Işıltılı Günler | `Işiltili Günler` | ✓ |
| Rıhtım İstasyonu | `Rıhtım Istasyonu Rıhıtım Istasyonu'` | ✓ |
| Rıhtım İstasyonu | `Rıhtım İstatyonu` | `Rıhtım İstayonu` |
| Düğümlü İp | `Düğmlü Ip` | ✓ |
| Ağız Tadı | `Ağiz Tadı` | ✓ |
| Ağız Tadı | `Ağiz Tadı` | `SEäıği rcêieaă Ağıs Tadi da xnıfa dăuı` |
| Çığırtkan | `ÇigğrT kaR` | `Çiğírtkan` |
| ÇIĞIRINDAN ÇIKTI | `ÇIĞİRINDAN ÇİKTİ` | `ÇIĞIIRINDAN ÇIKTI` |
| ÇIĞIRINDAN ÇIKTI | ✓ | ✓ |
| İLK GÜNÜN IŞIĞI | `İLK GÜNÜN IŞİĞİ` | ✓ |
| Büyükşehir Belediyesi | `Büyükşhir Belediyei Büeojıyçar Belediyesi` | ✓ |
| Büyükşehir Belediyesi | ✓ | `Büyükşehir Büykheir Belediyesi` |
| Hıçkırık | `Hiçkirik` | ✓ |
| Şöyle böyle | `Şöyle bÿde` | `Şöyle büyle` |
| Şöyle böyle | `Şöyle böde` | `Şöyle byde (-mluruurio! şqıxmlo döyle` |
| Iğdır'dan sevgiler | `Iğdir’dan sevgiler` | `Iğdir'dan sevgiler` |
| Göğe bakalım | `Göge bakalim` | ✓ |
| Göğe bakalım | `Göge bakalim` | ✓ |
