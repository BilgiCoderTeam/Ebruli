# Geliştirme günlüğü

En yeni kayıt en üstte. Ölçülmeyen şey yazılmaz.

## 1 Ocak 2027 · Ebruli 3.0 ve Ebruli Edit 2.0 durum raporu

**Karar** — Canlıda 2.6.0 korunuyor. 3.0 RC3 deneysel aday olarak kaldı. Edit 2.0 ilk 500 adımı tamamladı ve kaynak görüntüyü koruyamadığı için uzun eğitime geçilmedi. 19.20 UTC kontrolünde L40S üzerinde çizim servisi açıktı, eğitim kuyruğu boştu ve Vast.ai üzerinde aktif kiralama yoktu.

Bu kayıt deney ortamındaki çalışmaları özetliyor. Aday kodu, veriler, ağırlıklar ve üretilen görseller bu değişikliğe dahil edilmedi.

### Ebruli 3.0 karşılaştırması

A100 üzerinde 1024 × 1024 çözünürlükte 20 adımla 63 görsel üretildi. Ana testte 10 istem için ikişer tohum kullanıldı. Her çiftte başlangıç gürültüsü aynıydı. Tek değerlendirici, rastgele sıralanmış küçük önizlemelerde sürüm etiketlerini açmadan önce tercihini kaydetti.

| Deneme | Sonuç |
|---|---|
| 2.6 ile RC2, 20 çift | 2.6 için 11 tercih, RC2 için 7 tercih ve 2 beraberlik |
| RC1 kontrolü | Önceki adaydan 5 ek çıktı incelendi. Ana puana katılmadı. |
| 6 yeni mekân istemi, her biri 3 seçenek | RC2 beş kez, yeni açıklamayı kullanan 2.6 bir kez birinci oldu. Eski açıklamalı 2.6 altı kez sonuncu kaldı. |

Ana testte hem açıklama hem ağırlıklar değişti. Ek test bunları ayırdı. Konular ilk sonuçlara göre seçildiğinden bu küçük testten genel başarı oranı çıkarılamaz. Kız Kulesi için iki tohumda da 2.6 tercih edildi. Yağmur ifadesi zayıf kaldı.

RC3, tanınan ve stilize edilmemiş Efes Antik Tiyatrosu, Aspendos Antik Tiyatrosu, Taksim Meydanı ve Bursa Ulu Cami istemlerinde yeni açıklamayı ve 3.0 ağırlıklarını kullanıyor. Diğer istekler 2.6 yolunda kalıyor. RC3 için bağımsız genel kalite testi yapılmadı.

- A100 üzerinde iki geri dönüşte de 238 ağırlık tensörünün tamamı ilk değerleriyle eşleşti. Ek CPU bellek ihtiyacı 11,21 GiB.
- L40S üzerinde ayrı HTTP servisinde 3.0 geçişi ve istemci bağlantısının kesilmesi sonrasında kontrol görseli aynı tohumla piksel düzeyinde tekrar üretildi. Tek “Açık” tabela örneği OCR kontrolünü geçti. Yeni filigranla tam servis testi tekrarlanmadı.

### Eğitim verisi ve Kız Kulesi

62.563 satırlık manifest, kayıtlı ayarlar ve örnekleyici CPU üzerinde incelendi. Havuz büyüklükleri eğitim günlükleriyle uyuştu. Çekilişler mevcut kodla yeniden hesaplandı. Geçmişte işlenen örneklerin tek tek kaydı yok. 768 sütunu yalnız L40S yerel sırasını kapsıyor.

| Ölçüm | 768 px | 1024 px |
|---|---:|---:|
| Eğitim havuzu | 16.729 | 13.597 |
| Yeniden oynatılan yerel adım | 6.267 | 1.500 |
| Görsel dalında seçilen farklı kayıt | 11.735 | 2.087 |
| Türkçe açıklamasında Kız Kulesi geçen kayıt | 142 | 107 |
| Bu kayıtlardan seçilen farklı görsel | 101 | 8 |
| Türkçe adı içeren görselli çekiliş, tekrarlar dahil | 68 | 2 |

1024 aşamasındaki 3.000 seçimden 2.280'i görsel, 505'i kısa metin ve 215'i tercih dalına gitti. Kız Kulesi ile eşleşen 107 kaydın 65'inde aynı genel İngilizce açıklama vardı. Açıklamalarda “yağmur” veya “rain” bulunmadı. Fotoğrafların hava koşulları ayrıca doğrulanmalı. Kısa metin dalında 10 Kız Kulesi çekilişi vardı. “Kız Kulesi, yağmurlu bir gece” tam ifadesi havuzda olmasına rağmen seçilmedi. Bu dal görsel hedef kullanmıyor.

768 aşamasında A100 tarafında çok yüksek kırpma öncesi gradyanlar kaydedildi. Son ağırlıklara etkisi ölçülmedi. Asenkron LoRA paylaşımında A ve B faktörlerini ayrı ortalamak, gerçek ağırlık değişimlerini ortalamakla genel olarak eşdeğer değil. Sonraki pilotta bu iki belirsizliği dışarıda tutmak için tek GPU öneriliyor.

### Ebruli Edit 2.0

Taban, 2.6 zincirine 3.0'ın 768/best ve 1024/best ağırlıkları eklenerek oluşturuldu. 500. adımın ağırlıkları ve optimizer kaydı yedeklendi. Yüklemede 478 tensör birebir eşleşti.

Dört düzenleme ve bir değişiklik yapmama kontrolünün tümünde kaynak sahne bozuldu. Örneğin uçak otomobile dönüştü ve değişiklik istenmeyen oda yeniden çizildi. Uçak örneğinin hedef görüntüsü de komutla tam uyumlu değildi. Bu sonuçlarla başarısızlığı tek başına 3.0 tabanına bağlayamıyoruz.

### Sonraki çalışma sırası

1. Kız Kulesi ve diğer mekânlarda görünürlük, çekim açısı, saat, hava ve etiket doğruluğunu denetle. Yakın çekim gruplarını eğitim ve doğrulama arasında ayır.
2. Gerçekten eksik koşulları lisansı doğrulanmış görsellerle tamamla. Eğitimden önce Türkçe adın ve istenen koşulun aynı görselle kaç kez seçildiğini ölç.
3. Küçük bir tek GPU pilotunu 2.6 ve mevcut 3.0 ile aynı tohumlarda karşılaştır. Yeni istemleri ve bağımsız değerlendiricileri kullan. Genel üstünlük görülmeden canlı sürümü değiştirme.
4. Edit için önce VAE gidiş dönüşünü, referans kanalını ve yüksek gürültüde koşullandırmayı kontrol et. Aynı girdilerle taban ve yönlendirme etkilerini ayrı ölç. Kaynak koruma ve düzenleme birlikte doğrulanmadan uzun koşuyu başlatma.

## 30 Aralık 2026, 14:00 · 2.6.0 Hugging Face'te

- Halil'in isteğiyle yayınlandı; adres ve beğeniler aynı, eski hâl `v2.5.0` etiketinde. Yeni dosya yalnız `ebruli-dil-2.6.0.safetensors`; çizen ağırlıklar değişmedi, tırnaklı isteklerde eski dil parçası çalışıyor.
- Paketin isteği anlama kısmı işlemcide denendi, sınavdaki yanıtlarla uyuştu. Paketin tamamıyla çizim, kart dolu olduğu için denenmedi.

## 30 Aralık 2026, 13:15 · Kart nöbetçisi ve Türkiye dersi

- Kart artık kimse çizmiyorken eğitim koşuyor, istek gelince eğitim kaydedip çekiliyor ([docs/nobetci.md](docs/nobetci.md)). Canlı istekle iki döngü sınandı: ilk çizim 71 ve 75 sn, adım kaybı yok.
- `genel-1024`'ün neden işe yaramadığına dair en güçlü açıklama: Türkiye fotoğrafları ortalama bir kezden az görülmüş, ~40 konunun fotoğrafı hiç toplanamamış. Yeni ders sırada: `turkiye-768`, 9.000 adım.

## 30 Aralık 2026, 12:20 · 2.6.0 Atölye ve Mihenk'te

- Halil'in kararıyla sınav beklenmeden yayına alındı. Canlıda iki çizimle bakıldı: yazısız istek 13,9 sn, yazılı istek 15,6 sn ve yazı doğru. 100 yazı ve 56 konu sınavı bu hâliyle **yapılmadı**.
- Tek metin gövdesi iki dil parçası taşıyor (`urun` dalı, `govde.py`): kart belleği 39,4 GB yerine 32,4 GB.
- Bilinen kusur sürüyor: yazı istenmese de arkadaki tabelalarda bozuk yazı çıkabiliyor.
- Geçişte kod karta ulaşmadan eski sunucu kapatıldı, çizim yaklaşık 6 dakika kapalı kaldı. Bir daha önce yeni kod yerinde mi diye bakılacak.
- Mihenk'e "ebruli" düğmesi geldi: herkese günde 5 çizim.

## 30 Aralık 2026, 05:15 · Üç dil dersi ve 2.6.0 adayı

Gece üç ders eğitildi, hiçbiri tek başına 2.5.0'ın yerini almadı; `dil3`, `dil5` ve `dil7`nin karışımı aldı (aday, henüz sürüm değil). Kişi adları 30/60 → 52/60. Bildirilen simitçi arabası, serpme kahvaltı, kalemlik, mızıka, fındık, zurna ve oyuncu odası düzeldi. Tablo, görseller ve hâlâ yanlış olanlar: [docs/dil-dersi.md](docs/dil-dersi.md).

- **Hata:** `dil6`da sözcük dosyası yeniden karılınca sınav sözcükleri derse girdi; 111/150 sonucu atıldı. Artık sınav dosyası dersten dışlanıyor.
- Dersler Atölye açıkken yapıldı: metin parçaları sırayla karta alınınca Atölye 25 GB'a sığıyor, çizim 14 yerine ~30 sn.

## 29 Aralık 2026, 22:35 · Atölye'nin ilk günü, ad dersi ve gece dersi

- **Atölye** davetli kullanıma açıldı; "Yanlış çıktı, bildir" düğmesiyle ilk gün 20 bildirim geldi. En sık sorun isteği yanlış anlamak, sonra görsele istenmeyen yazı. Düzen, hız ve bildirimler: [docs/atolye.md](docs/atolye.md).
- **Paralel çizim denendi, kazanç yok:** toplu geçişte görsel başına süre değişmiyor (1, 2, 4 görsel: 320 ms).
- **Ad dersi (`dil4`)** adları korumayı öğrendi (görülmemiş 60 kişide 34 → 55) ama tanımadığına meslek uyduruyor; alınmadı.
- **Vikipedi'den ad tanıma** (`ad.py`, `urun` dalı): yeni 14 addan 9'unu buldu, 12 tuzak isteğin hiçbirini ad sanmadı. Sunucuya bağlı değil.
- **Gece dersi (`dil5`)** 22:32'de başladı: sözcük, yazım hatası, meslek uydurmayan adlar. Düzeni ve sınavı: [docs/dil-dersi.md](docs/dil-dersi.md).
- **Yapılmayan:** gerçek kişilerin yüzünü öğretmek. Sahte fotoğraf üretimini kolaylaştırır.

## 29 Aralık 2026, 21:20 · AltDiffusion-m18 aynı 100 yazıda: 0

![Karşılaştırma](docs/img/rakipler.png)

Aynı 100 istek ve tohum, 768 px (modelin kendi boyu), 50 adım, cfg 7,5, fp16. Harf ipuçlu ve ipuçsuz iki tur, ikisinde de 0/100. Model önce iki kedi isteğiyle denendi (İngilizce ve Türkçe), ikisini de doğru çizdi. Sözcük bölücü `xlm-roberta-large`'dan alındı.
BAAR5-IMG'nin çalıştırma kodu yok, Türkçe Mini Görsel Üretici'nin ağırlıkları yüklü değil, MertLens izne bağlı: sınanmadılar.

## 29 Aralık 2026, 20:40 · 2.5.0 erken erişim olarak Hugging Face'te

[bilgicoderteam/Ebruli](https://huggingface.co/bilgicoderteam/Ebruli): görsel LoRA, dil parçası (bf16), tek dosyalık `ebruli_pipeline.py`, model kartı, lisans.

- Yayın kodu, sınavı yapan kodla aynı 8 yazıda karşılaştırıldı (20 adım, aynı tohum): çizimler çok yakın ama birebir değil, doğru yazı 5/8'e karşı 6/8.
- Tepe bellek 24,9 GB; parçalar sırayla girince 12,8 GB. 1024 px, 30 adım: 25 sn ve 38 sn (L40S).
- Yazısız isteklerde "text, letters…" olumsuz istemi: sekiz istekten birinde istenmeyen pankartı kaldırdı, saatteki yazıyı kaldıramadı.
- Pakette okuyup yeniden çizme yok; karttaki sayı bu yüzden 73, 92 değil.
- Girişsiz indirme, dosya özetleri ve dil parçası denendi. Boş bir ortamda sıfırdan kurulum denenmedi.

## 28 Aralık 2026, 18:55 · Magibu iş ortağımız

Magibu ile iş ortaklığı için anlaşıldı. Logosu README'ye ve [ebruli.art](https://ebruli.art)'ın son sayfasına kondu. Logo [magibu.ai](https://magibu.ai/)'den alındı, değiştirilmedi.

## 29 Aralık 2026, 11:45 · Son sınav ve 2.5.0

**Hiç kullanılmamış 100 yazı** (eğitimde, tercih çiftlerinde ve önceki sınavlarda yok; 16 sahne kalıbı). İngilizce tarif + harf ipucu, tek çizim, 30 adım:

| | Harfi harfine doğru |
|---|---|
| Z-Image (A100) | 23/100 |
| **2.4.0 ağırlıkları (L40S)** | **73/100** |

**Bütün sistem, yalnız kısa Türkçe istekle** (dil parçası + ipucu + yarıda okuyup yeniden çizme, en çok 3 çizimlik iş): okuyucular **98/100** dedi. 100 görselin hepsine gözle bakıldı: **92/100**. Okuyucunun kaçırdığı altı yanlış: "Köşe, Çeşmesi" (virgül), "Caz" (z'ye çengel), "Yıldıızın", "Yalnz", "Şĕnliği", "Kayı̧p" (ı'ya çengel). 75'i ilk denemede bitti, yazı başına ortalama 28 saniye.

![Yüz yazının tamamı](docs/img/son100.webp)

*Ebruli 2.5.0, seçme yok.*

**Kısa Türkçe istek, 56 konu.** 40 genel konunun hepsinde istenen şey çizildi (tek kişinin gözüyle). 16 kültür konusundan yanlış ya da eksik olanlar: serpme kahvaltı (sofra boş), simitçi arabası, el öpen çocuk, dedeler (büyükanne çiziyor), davul zurna (çalgılar), anneannenin dolması.

![Ebruli 2.5.0, 56 kısa Türkçe istek](docs/img/surum-2.5.0-56.webp)

- Türkçe istek, tarifin arkasına eklenince yerellik korunuyor: köy evi Türk evi, İznik çinisi tabak. Bedeli: bazen istekteki kelime görselin üstüne yazılıyor.
- Gece eğitimi (`genel-1024`) alınmadı: aynı 16 kültür konusunda 2.4.0'dan açık farkı yok.
- **Tarzlar** (16 kısa istek): suluboya, karakalem, yağlı boya, çizgi film, piksel, minyatür, çocuk kitabı, kâğıt kesme ve ebru deseni iyi. Vosvos yerine ördek, çay bardağı yerine kapaklı fincan; afişte istenmeyen uydurma yazı.
- **Düzeltilecek:** "anime tarzında şemsiyeli bir kız" isteği, istenmediği hâlde dekolteli çizdi. Düzeltildi (`kisi.py`): insan geçen isteklerde olumsuz istem kullanılıyor; sekiz istekte denendi, giyim olağanlaştı, konu bozulmadı. Tam güvence değildir.
- **Adım sayısı**, aynı 100 yazı, tek çizim: 30 adım 73, 20 adım 69, 14 adım 62, 10 adım 58. Deneme sayfasında 20 adım yeterli görünüyor.
- Üretilen dosyaya "yapay zekâ ile üretildi" bilgisi yazılıyor (`isaret.py`).

## 29 Aralık 2026, 08:20 · Dil parçası: kısa Türkçe istek artık anlaşılıyor

![Aynı 40 Türkçe istek: 2.4.0 ve dil parçası eklenmiş hâli](docs/img/dil-parcasi-40.webp)

*Aynı 40 kısa Türkçe istek, tohum 42, 30 adım, seçme yok. Solda 2.4.0, sağda aynı ağırlık + dil parçası.*

- Kodlayıcının LoRA'sı (r=32, 6.000 adım, 301 bin çift, 2,5 saat): görülmemiş açıklamalarda kayıp 1,66 → 0,071, kültür ve yazı sahnelerinde 2,41 → 0,232.
- Çilek, lavanta, kol saati, tekir, kumsal, samanyolu, suluboya, fesleğen, kale surları düzeldi; sepya portre renklendi.
- **Kusurlar:** bazen ekleme yapıyor (otomobile bayrak, astronota mavi giysi, yağmurlu caddeye sis). Az bilinen kelimeler çok gösterildiği için. Doğal sıklıkta 1.200 adımlık ek ders sürüyor.
- **Kayıp:** İngilizceye dönünce yerellik azalıyor: "bahçeli köy evi" artık Türk evi değil İngiliz evi gibi. Çözümü aranacak.
- Bu bir çeviri adımıdır, yalnız modelin kendi parçasıyla yapılır; ek model inmez.

## 29 Aralık 2026, 05:35 · Gece eğitimi Türkçe anlamayı düzeltmedi; model kelimeleri aslında biliyor

- **Genel kalite eğitimi** (1.400 adım, 02:43'te bitti): kültür fotoğraflarında doğrulama kaybı düştü (`ebru` 0,292 → 0,269, `commons_ara` 0,356 → 0,341), harfler korundu (34/45; tabanı 35/45). Türkçe istekli 40 konuda belirgin kazanç yok: çilek, lavanta, kol saati hâlâ yanlış. Yeni sürüm sayılmadı.
- **Anlama turu** (yalnız metin; Türkçe istek, İngilizcesinin cevabını öğrenir): 500 adımda ölçü 0,0097 → 0,0096. Kumullar, taş köprü ve tekneler düzeldi, çilek düzelmedi; bazı konular bozuldu. Bu yolla kelime öğretmek çok yavaş.
- **Asıl bulgu:** Z-Image'ın kendi metin kodlayıcısı (Qwen3-4B) bu kelimeleri biliyor. Ona doğrudan sorunca eğitimsiz hâliyle "Kase içinde taze çilek" → "Fresh strawberry in a bowl", "Kol saati" → "Wristwatch" diyor. 40 konunun çoğu doğru; tekir, kumsal, suluboya, fesleğen yanlış. Yani bilgi içeride, görsel tarafa Türkçe hâliyle geçmiyor.
- **Yeni yol** (`dil.py`, `scripts/dil_egit.py`): kodlayıcı isteği önce kendi içinde İngilizceye döker, görsel model onu okur. Ek model inmez. Zayıf kelimeler için PD12M'nin 12,2 milyon açıklamasından konu dengeli 301 bin çiftle küçük bir LoRA eğitiliyor (05:27'de başladı). Bu bir çeviri adımıdır; görsel tarafın Türkçeyi çevirisiz anlaması ayrı ölçülmeye devam edecek.

## 28 Aralık 2026, 22:45 · Genel konulardaki hatanın sebebi çizim değil, Türkçeyi anlamak

![Aynı sekiz konu: Türkçe istek, İngilizce istek, Z-Image](docs/img/turkce-ingilizce-8.webp)

*Aynı 40 konu, tohum 42, 30 adım ([hepsi](docs/img/turkce-ingilizce-40.webp)). Yukarıdaki sekizi farkın büyük olduklarından seçildi.*

- 2.4.0 İngilizce istekle 40 konunun 40'ında istenen şeyi çizdi (tek kişinin gözüyle; deniz feneri küçük kaldı). Türkçede yapamadığı çilek, lavanta, kol saati, tekir kedi, samanyolu, kale surları düzeldi, sepya portre renklendi.
- İngilizce istekte Ebruli ile Z-Image birbirine çok yakın. Yani ince ayar genel çizimi bozmamış; kötü görünen örneklerin çoğu yanlış anlaşılan Türkçe istekti.
- 21:30 kaydındaki "sepyanın sebebi görünüm LoRA'sı değil" sonucunu tamamlıyor: sebep Türkçe istek.
- **Sonuç:** kısa Türkçe isteği çizimden önce İngilizceye çeviren yardımcı isteğe bağlı değil, varsayılan olmalı.
- **Yayın öncesi sınav hazır:** eğitimde ve önceki sınavlarda geçmeyen 100 yazı, 16 sahne kalıbı, ipuçlu. Z-Image 23/100. Ebruli son modelle bir kez sınanacak.

## 28 Aralık 2026, 21:30 · 90 istem: 2.4.0 61, ikinci tercih turu 63. Yeni sürüm yok

İkinci tur: 2.4.0'ın üstüne 193 istemden 278 çift, 240 adım. L40S, aynı tohum, İngilizce tarif + ipucu:

| | İlk 45 (2.4.0 buna bakılarak seçildi) | Öteki 45 | Toplam |
|---|---|---|---|
| Z-Image (A100) | 10 | 9 | 19 (%21) |
| 2.4.0 | 33 | 28 | **61 (%68)** |
| 2. tur | 35 | 28 | 63 (%70) |

- Fark iki yazı, öteki yarıda sıfır: kazanç kanıtlanmadı, 2.5.0 denmedi. Zarar da görünmediği için gece eğitiminin tabanına katıldı.
- **2.4.0 için bundan sonra %76 değil %68 yazılacak:** 34/45, seçimin yapıldığı yarıdan geliyordu.
- **Yarıda okuyup yeniden çizme** (en çok 3 çizimlik iş, 2.4.0, A100): 90 istemin 79'unda okuyucular doğru dedi (%88). Seçen ile ölçen aynı okuyucu, gözle denetlenmedi.
- **Görünüm gücü** 0 / %20 / %35: yaşlı adam portresi üçünde de sepya, renkler neredeyse aynı. Sepyanın sebebi görünüm LoRA'sı değil.
- 21.03'te gece eğitimi başladı (`configs/genel_1024.yaml`).

## 28 Aralık 2026, 19:30 · Adil kıyas: Z-Image'a da aynı ipucu verildi

Aynı İngilizce tarif, aynı harf ipucu, aynı tohum, 30 adım, aynı iki okuyucu (A100):

| Görülmemiş ilk 45 istem | Harfi harfine doğru |
|---|---|
| Z-Image | 10/45 (%22) |
| **Ebruli 2.4.0** | **34/45 (%76)** |

- 90 istemin tamamında Z-Image 19/90 (%21), doğru harf %87,2, `ı` %39. 2.4.0'ın 90'lık sonucu bu akşam çıkacak.
- 90 istem 30 ayrı yazıdan oluşuyor; sahneler farklı, yazılar tekrar ediyor. 2.4.0 ilk 45'e bakılarak seçilmişti.
- **Yarıda bırakma** ürün koduna girdi (`sample.best_of`): yazı 15. adımda okunur, yanlışsa çizim tamamlanmaz. Gerçek modelle denemesi sırada.

## 28 Aralık 2026, 16:00 · Tercih eğitimi: 200. adım kaldı (2.4.0), 400. adım daha iyi değil

Görülmemiş aynı 45 yazı, aynı kart (L40S) ve tohum, İngilizce tarif + harf ipucu:

| | Harfi harfine doğru | Harf doğruluğu |
|---|---|---|
| **2.4.0** (200. adım) | **33/45 (%73)** | %98,5 |
| 400. adım | 30/45 (%67) | %98,3 |

- Aynı 45 yazıda 2.3.1, A100'de 28/45'ti; 2.4.0 orada 34/45 (6 yazı düzeldi, bozulan yok). İki kart arasında bir yazılık fark var.
- 33 ile 30 arasındaki fark bu kadar az yazıda şans da olabilir. Kesin olan: 200 adım fazladan eğitim bir kazanç göstermedi, bu yüzden durduruldu.
- 2.4.0 bu 45 yazıya bakılarak seçildi; yayından önceki son sınav **başka** yazılarla yapılacak.
- 2. tur için L40S ve A100, 2.4.0'ın kendi çizimlerinden yeni çift topluyor. Sınavı geçerse 2.5.0 olur.

## 28 Aralık 2026, 14:00 · 40 genel konu, görülmemiş yazılar, yarıda okuma

**Genel konular.** Aynı kısa Türkçe istek ve tohum (42), 30 adım, seçme yok. Her çiftin solu Z-Image, sağı Ebruli (son_1024b, görünüm %35).

![İlk 20 konu](docs/img/kalite-1.webp)
![Son 20 konu](docs/img/kalite-2.webp)

- Ebruli kısa Türkçe isteği daha sık anlıyor: su bardağı, avuçta fidan, pasta dilimi, atlar, motosiklet, spor ayakkabı, kulaklık, samanyolu, taş köprü. Z-Image bunlarda başka bir şey çiziyor ya da görsele anlamsız yazı basıyor.
- Ebruli'nin kötü olduğu yer: yaşlı adam portresi eski sepya fotoğrafa dönüyor, deniz feneri neredeyse yok, bazı sahneler daha soluk.
- İkisinin de yapamadığı: kol saati, taze çilek, lavanta tarlası, tekir kedi, kumsaldaki köpek, kale surları.
- Değerlendirme tek kişinin gözüyle, tek tohumla. İngilizce istekle fark kapanabilir; ölçülmedi.

**Görülmemiş 45 yazı** (İngilizce tarif + harf ipucu, aynı kart ve tohum): dün geceki model 29/45 (%64), bu sabahki model %35 görünümle 28/45 (%62). **Sabahki eğitimin kolay yazılardaki kazancı görülmemiş yazılara geçmedi.**
Aynı 45 yazıda dün geceki model: Türkçe 16, Türkçe + ipucu 19, İngilizce 21, İngilizce + ipucu 28 (T4'te).

**Yarıda okuma.** 30 adımlık çizimin 15. adımındaki ön izlemede "yazı doğru mu" kararı 45 görselin 45'inde sonuçla aynı; 10. adımda 42'sinde. Yanlış çizim yarıda bırakılabilir.

**Tercih eğitimi** 12.57'de başladı: 162 istemden 241 çift, görünüm %35. Devin'in T4'leri kota bitince 12.28'de durdu.

## 28 Aralık 2026, 10:55 · Görünüm LoRA'sı manzarayı bozuyor (Halil fark etti)

![Z-Image ve görünüm gücünün dört değeri](docs/img/gorunum-gucu.webp)

*Aynı istem, tohum 42, 30 adım, seçme yok. Harf LoRA'sı Ebruli sütunlarının hepsinde açık; yalnız görünüm LoRA'sının (foto-768) gücü değişiyor.*

- Güç arttıkça manzara kararıyor, sisleniyor, ayrıntı ve gökyüzü kayboluyor. %100 (şimdiki) manzarada Z-Image'dan kötü.
- Tabelada %0, %35 ve %65 "Çınaraltı" yazdı, %100 "Çınarıaltı". Tek örnek; %35'in harflere etkisi 64 istemle ölçülüyor.
- Kahvaltıda ise görünüm LoRA'sı isteğe yaklaştırıyor: Z-Image yalnız çay ve tarçın çiziyor. Hiçbir güçte gerçek bir serpme kahvaltı yok.

## 28 Aralık 2026, 10:20 · Bu sabahki eğitim çizime yaradı: %55 → %69

Dün geceki model (son_1024) ile bu sabahki (son_1024b, 861. adım) aynı 64 istem ve tohumla çizdi: 16 kalıp, ipuçlu, 1024 px, 20 adım; yazılar eğitimdekilerin benzeri ama aynısı değil.

| | Harfi harfine doğru | İngilizce istem (41) | Türkçe istem (23) |
|---|---|---|---|
| Dün geceki | 35/64 (%55) | %54 | %57 |
| **Bu sabahki** | **44/64 (%69)** | **%78** | %52 |

- 15 yazı düzeldi, 6 yazı bozuldu (işaret sınaması p = 0,08): güçlü bir işaret, kesin değil. Asıl karar, görülmemiş yazılarda T4'lerdeki 45'lik sınavda.
- Bir önceki kayıtta harf çiftleri için "oranı yükseltmedi" yazmıştım. Ayırt etme oranı gerçekten kıpırdamadı ama çizim iyileşti; kazancın harflerin tek tek söylenmesinden mi, gürültünün ilk adımlara toplanmasından mı, çiftlerden mi geldiği **bilinmiyor**.
- Kalan 20 yanlışın 6'sı tekrar ya da uydurma ek yazı, 14'ü harf hatası.

Tercih verisi bu sabahki modelle toplanıyor.

## 28 Aralık 2026, 09:55 · Düzeltme: model harfi görüyor, hata yerleşimde. Sıra modelin kendi çizimlerinden öğrenmesinde

Bir önceki kayıttaki "model tek harfi görmüyor" sonucu **abartılıydı**: fark bütün yazının ortalamasında ölçülüyordu, oysa "ı" ile "i"nin ayrıldığı yer yazının %1-5'i. Yalnız ayrılan yerde ve temiz görsellerde yeniden ölçüldü (48 çift, harf çiftleriyle eğitilmemiş son model):

| Doğru tarifi seçme oranı | ı/i | Öteki nokta, kuyruk | Fazla ya da eksik harf | Yer değişen | σ 0,75 | σ 0,85 | σ 0,92 | σ 0,96 |
|---|---|---|---|---|---|---|---|---|
| ipuçlu, toplam **%81** | %86 | %71 | %86 | %75 | %75 | %92 | **%100** | %58 |

- Yazının yeri belli olduktan sonra (σ 0,85-0,92) model doğru harfi zaten biliyor. Yanlış, daha önce, kelimeyi yerleştirirken oluyor: harf sayısı tutmuyor, kelime iki kez geliyor ("Keskin Börekçisi" altında bir daha).
- Harf çiftleri iki turda (toplam ~260 adım) oranı yükseltmedi (%75 → %75; hata farkı 0,342 → 0,358). Zaten bilinen şeyi pekiştiriyordu; 861. adımda durduruldu, ağırlık yedekte.

**Yeni yol: tercih eğitimi** (Diffusion-DPO; `data/tercih.py`, `train._prefer_step`). Model aynı istemle birkaç kez çizer, iki okuyucu okur; doğru yazılı görsel yanlış yazılıya tercih ettirilir. Böylece hata, modelin kendi çizim yolunda düzeltilir.
İstemler 16 ayrı kalıpta (tabela, neon, kitap, tişört, pasta, taş...), sınavdaki yazılar yok. Veri toplama 09.43'te başladı.

**Çizim 1,8 kat hızlandı** (`draw.Painter`): diffusers koşullu ve koşulsuz geçişi tek yığında yapıyor; metin boyları farklı olduğu için dikkat maskesi gerekiyor, maske de flash attention'ı kapatıyor. İki geçiş ayrılınca L40S'te adım başına 1,17 sn yerine 0,64 sn.

![Bu sabahki modelin ilk dört çizimi, seçme yok](docs/img/hizli-cizim.webp)

*Bu sabahki model, 20 adım, ilk dört istem, seçme yok. İlkinde yazı iki kez gelmiş.*

## 28 Aralık 2026, 08:35 · Model tek harfi görmüyor: eğitim harf çiftleriyle sürüyor

> Bu kaydın sonucu sonradan düzeltildi: bkz. 09:55.

**Ölçüm.** Görülmemiş yazı sahnelerinde aynı görsel ve aynı gürültü iki tarifle sınandı: biri doğru, öbüründe yazının tek harfi değişmiş ("Kuru fasulye" / "Kuru fasulyye").
Model doğru tarifte daha az hata yapmalı. 24 görselde doğruyu seçme oranı (yazı tura %50): ipucusuz Türkçe **%38**, ipuçlu Türkçe **%71**, ipuçlu İngilizce %50. Örnek az, ama sonuç açık: tek harflik fark modelin hatasına neredeyse hiç yansımıyor.
Olağan kayıpta harfin payı, yazının nereye ve hangi yazı tipiyle geleceği belirsizliğinin içinde kayboluyor. Yazı hatasının 500. adımdan sonra düzleşmesini de bu açıklıyor.

**Harf çiftleri** (`data/harf.py`, `train._pair_step`). Her örnekte bir görsel ve iki tarif var; görseldekini söyleyen tarif yaklaştırılır, tek harfi farklı olan uzaklaştırılır.
Görsel, gürültü ve σ aynı olduğu için belirsizlik iki tarafta birbirini götürür, geriye yalnız harf kalır.

- Yazıların yarısı bilerek bozuktur ve **görselde de bozuk durur**; %40'ı anlamsız hecedir. Yoksa model harfe değil "böyle kelime yok"a bakmayı öğrenirdi.
- İtiş yalnız σ 0,72-0,975 arasında: altında harf zaten görünüyor, üstünde yazının yeri bile belli değil. Model iki tarifi ayırt ettikçe itiş kendiliğinden zayıflar.
- Görseller eğitim sırasında üretilir, diskte yer tutmaz. 2B'dirler; yazının dışında hedef yine taban modelin cevabıdır, görünüm değişmesin.

![Üstte çalışırken üretilen görseller, altta öğretilen bölge](docs/img/harf-ciftleri.webp)

L40S'teki devam eğitimi 602. adımdan (08.22) beri böyle: örneklerin %40'ı harf çifti. Adım başına süre 1,4 kat uzadı (0,70 → 0,51 görsel/sn), bitiş ~16.45. Her 100 adımda aynı 40 çiftte ayırt etme oranı ölçülüyor; başlangıç **%62,5**.
Bu bir deneme: oran yükselip de sınavdaki yazılar düzelmezse 581. adımdaki ağırlığa dönülür (yedekte).

## 28 Aralık 2026, 07:45 · Son eğitim ve sınavı bitti; harf ipucu; Ebruli artık 16 GB'lık T4'te de çiziyor

**1. Son eğitim** (`son_1024`, 1024 px) iki kartla birlikte yürüdü: hocanın L40S'i ve Colab'dan kiralanan A100. 00.07 → 05.21, toplam 3.200 adım (A100 1.750, L40S 1.450); tek kartla ~13 saat sürecekti.
Her kart kendi verisiyle eğitir, 50 adımda bir yalnız öğrendiği farkı merkeze yollar, birleşmiş ağırlığı geri alır (`ortak.py`). Kart düşerse, geç katılırsa ya da bozuk sayı yollarsa öbürü etkilenmez; altı durum da testli.

| Doğrulama | Başta | 500. adım | Sonda |
|---|---|---|---|
| Yazı bölgesindeki hata | 0,3655 | 0,3506 | 0,3468 |
| Taban modelin görünümünden kayma | 0,0033 | 0,0003 | 0,0002 |
| Türkçe ile İngilizce istemin farkı (`pd12m_tr`) | 0,0032 | 0,0010 | 0,0009 |

![Son modelin ilk on görseli](docs/img/son-model.webp)

**2. Harf sınavı.** Eğitimde geçmeyen 30 yazı × 3 kalıp, 1024 px, 30 adım, kendi okuyucumuz:

| | Harfi harfine doğru | Doğru harf | `ı` | Tahta tabela | Beyaz zemin | Neon |
|---|---|---|---|---|---|---|
| 2. aşama | 35/90 (%39) | %90,9 | %75 | 10/30 | 14/30 | 11/30 |
| **Son model** | 33/90 (%37) | **%92,8** | **%86** | 7/30 | 13/30 | 13/30 |

- Görünüm hedefe ulaştı, harfler yerinde saydı. Yazı hatası 500. adımdan sonra neredeyse düz: aynı eğitimi uzatmak çözüm değil.
- Tahta tabelalarda 15 yazı doğru, ama 8'inin yanında uydurma ek yazı var ("Kırmızı Şapka 01 to 3b nout").
- Kalan yanlışlar aynı kelimelerde toplanıyor: "Çırağan" üç kalıpta da "Çıragan", "Ağırbaşlı" iki kalıpta "Ağrızbaşlı". Metin kodlayıcı kelimeyi parça parça görüyor; model o parçanın harflerini bilmiyor.

**3. Harf ipucu.** İstemin sonuna harfler tek tek yazılıyor: `Yazının harfleri: Ç ı r a ğ a n, Y o k u ş u.`

- Model buna hiç eğitilmemişken aynı sınavda **41/90 (%46)** doğru, ipucusuz 33/90; doğru harf %92,8 → **%95,2**, `ş` %83 → %100, `ö` %81 → %95. 12 yazı düzeldi, 4 yazı bozuldu (işaret sınaması p = 0,08).
- Yan etkisi: bazen kelimeyi iki kez yazıyor ("Günübirlik Tur Tur") ya da harfleri aralıklı diziyor. Devam eğitimi bunu da hedefliyor.
- Gece yaptığımız küçük deneme etkiyi olduğundan büyük gösterdi ("dört yanlışın üçü düzeldi"): yalnız yanlış çıkan yazılar, başka bir kartta, yani başka gürültüyle yeniden çizilmişti; bir kısmı zaten şansla düzelirdi. Ders: yalnız başarısız örneklerle deneme yapılmaz.
- Çizmeden ölçüm (129 görsel, aynı gürültü, yazı bölgesindeki hata) etkiyi gösteriyor: ipucu **sonda** −0,0037 ± 0,0008, başta −0,0001 ± 0,0009, yazıyı yalnız tekrarlamak −0,0015 ± 0,0005.
- Etki yalnız çizimin ilk adımlarında: σ > 0,96'da −0,0108, 0,9-0,96'da −0,0054, 0,7-0,9'da −0,0011, **σ < 0,7'de sıfır**. Hangi harfin geleceği orada çoktan belli. Oysa yazılı örneklerin %34'ü o aralığa gidiyordu.

**4. Devam eğitimi** (`son_1024b`, L40S, 2.400. adıma kadar): model ipucunu kullanmayı eğitimde öğrensin diye harfler tariflerin %80'inde tek tek de söyleniyor; yazılı görsel payı 0,44 → 0,66;
yazılı örneklerin gürültüsü σ > 0,7'ye toplandı (altında %34 → %18); yazının hemen çevresi, yerleşimin belirlendiği adımlarda (σ > 0,6) görselden öğreniliyor ki model oraya fazladan yazı eklemesin.
İlk 381 adımı A100 eski ayarla yaptı; Colab'a ayrılan 105 birim bitince o makine kapandı. Halil 50 birim daha onayladı, A100 boşalınca yeniden katılacak.

**5. T4'te çizim** (`urun` dalı, `python -m ebruli.t4`). bf16'sı olmayan 16 GB'lık kartta Z-Image fp16'da simsiyah çıkıyordu. Katmanların içindeki sayılar fp16'nın sınırını (65.504) aşıyor: dikkat katmanının anahtarı ve çıkışı, besleme katmanının kapı çarpımı.
Taşan her yerin ardında RMSNorm var ve RMSNorm ölçekten etkilenmez. Girişi küçültüp normun `eps`'ini aynı oranda küçültmek sonucu değiştirmeden taşmayı önlüyor. 1024 px, 30 adım: görsel başına 3 dakika 14 saniye, 13,4 GB.
Artık harf sınavları T4'lerde yapılabiliyor, L40S eğitimde kalıyor. Colab'ın kendisinde henüz denenmedi.

![T4'te çizilen ilk iki görsel](docs/img/t4-ilk.webp)

*T4'te çizilen ilk iki görsel, seçme yok: `Üzerinde "Yığınla Kitap" yazan ahşap bir tabela` (ipuçlu) ve `İnce belli bardakta demli bir çay, arkada Boğaz manzarası, gün batımı`.*

## 27 Aralık 2026, 21:25 · Son eğitim yeniden kuruldu: 3B görünüm giderildi, hedef gerçek fotoğraf

**1. Kusur.** Yeni eğitimin 4.500. adımı harfleri doğru yazıyordu ama her şeyi Blender sahnesi gibi dümdüz çiziyordu (aynı istem, aynı tohum; ince ayrıntı ölçüsü, büyük = keskin):

| | Z-Image | 2. aşama | Yeni, 4.500. adım | Yeni, düzeltmeden sonra |
|---|---|---|---|---|
| Boğaz'da çay, uzun İngilizce tarif | 5,65 | 3,97 | **1,58** | 4,64 |
| "Işıklı Köşk" tabelası | 8,20 | – | **0,92** | 7,37 |

- Sebep: yazılı 3B sahnelerin (%42) görselin tamamı hedef alınıyordu; boş istem ise taban modele bağlıydı. CFG, koşullu dalın kaymasını koşulsuz dala göre büyüttüğü için kayma abartılmış olabilir (sınanmadı).
- LoRA yalnız bazı adımlarda açılarak bakıldı: σ<0,7'de kapatmak görünümü değiştirmiyor. LoRA σ=0,97'de açılınca yazı doğru ("Işıklı"), 0,93'te açılınca taban modelin yanlışı kalıyor ("Işkli").
  **Harfin de sahnenin de kararı ilk adımlarda, σ>0,93'te veriliyor.** Önceki ayar yazılı örneklerin yalnız ~%7'sini o aralığa gönderiyordu.

**2. Düzeltme** (`flow.anchored_loss`, 400 adım, 45 dakika): sahnelerden yalnız yazının olduğu yer öğrenilir, dışında hedef taban modelin cevabıdır; yazılı örneklerin yarısı bütün σ aralığına yayılır.

![Dört yazı denemesi](docs/img/yazi-deneme.webp)

Dört istem, tek tohum, seçme yok: üçü harfi harfine doğru, birinde yalnız `İ`nin noktası `ğ` şapkası olmuş. Asıl karar 300 istemlik sınavda.

**3. Hedef görünüm değişti.** Halil çay görsellerini karşılaştırdı: Z-Image'ın uzun tarifle çizdikleri "yapay zekâ işi" duruyor, tanıtım filmindeki [1. aşama görünümü](docs/img/cay/cay-4.webp) isteniyor.
O görünüm gerçek fotoğraflardan geliyordu (1. aşamanın %84'ü); son eğitim ise PD12M'de fotoğrafı değil, Z-Image'ın cevabını hedefliyordu.

- PD12M'den seçtiğimiz 10.000 görselin 5.344'ü fotoğraf değil: 2.722'si siyah-beyaz, 2.302'sinde yazı, 1.600 kadarı çizim ya da tablo. Ayıklandı (`manifest.NOT_PHOTO`), kısa kenarı 768'den küçükler de çıktı: 11.485 PD12M + 5.304 kültür fotoğrafı.
- 1. aşama olduğu gibi yayınlanamaz: %16'sı araştırma lisanslı SA-1B. Görünüm serbest lisanslı fotoğraflarla yeniden öğretiliyor.

**Yeni sıra** (`scripts/son.sh`): harfler (bitti) → `foto_768`: yalnız gerçek fotoğraf, 2.000 adım → `son_1024`: bu görünüm taban modele eritilir, harfler onun üstünde 3.500 adım sürer, görünümden kayması cezalandırılır. Bitiş 28 Aralık ~13:00.
Yayında iki LoRA `ebruli join` ile tek dosya olur; küçük bir Z-Image kopyasında sonucun aynı kaldığı sınandı.

**Kayıt güvenliği.** Kayıt aralığı 1.000 adımdan 250'ye indi; yarım kayıt oluşmuyor, dolu disk ya da bozuk kayıt eğitimi düşürmüyor, makine kapanırken eğitim kendini kaydediyor (`tests/test_checkpoint.py`).
Gerçek eğitimde sınandı: kapatma işaretinden 25 saniye sonra kayıt hazırdı, 21. adımdan sürdü. Her kayıt birkaç dakika içinde ikinci bir sunucuya, sha256 denetimiyle yedekleniyor.

**4. Çiz, oku, doğrusunu seç** (`urun` dalı): 2. aşama sınavından hesap, eğitimde geçmeyen 30 yazı: tek denemede %39, iki denemede %56, üç denemede %63 doğru. Gerçek modelle henüz denenmedi.

## 27 Aralık 2026, 17:05 · İstem yardımcısı: biçim tamam, içerik zayıf; hedef metinler yenileniyor

**1. deneme.** Bilge-9B LoRA, 7.900 çift (Türkçe istem → fotoğraf tarifinin İngilizce çevirisi), T4'te 2 saat 45 dakika. Sınavda 54/54 kullanılabilir, tırnaklı yazı 15/15 aynı.
Metinleri tek tek okuyunca içerik yetersiz: "su altında mercan resifi" → gökyüzü ve tekne; "eşeğe ters binmiş" → "akıntının tersine"; "cam şişede gemi" → şişe yok;
sıradan istemlere limon dilimi, motosiklet gibi alakasız şeyler ekliyor. **Sebep veri:** hedefler istem değil, rastgele bir fotoğrafın tarifi; model de öyle bir fotoğraf uyduruyor.

**2. yol.** Hedefi Qwen3.5-9B (Apache 2.0) yazıyor: önce isteği aynen çevir, sonra yalnız sahneye ait ayrıntı ekle; 52 maddelik Türk kültürü sözlüğünden isteme uyan notlar ve dört örnek veriliyor.
Aynı 54 istemde okundu: konular doğru (semazenin beyaz eteği ve keçe külahı, Van kedisinin iki renk gözü, eşeğe ters oturan Nasreddin Hoca), alakasız ekleme yok; tek belirgin hata "cam şişede gemi"de geminin de camdan olması.
Üç T4'te ~8.200 örnek bu yolla üretiliyor; Bilge bununla yeniden eğitilecek. Bilge yetişemezse Qwen3.5-9B aynı yönergeyle doğrudan kullanılabilir.

**Son eğitim, 2.000. adım:** `val_pd12m_tr` 0,0032 (başlangıç 0,0068), `yazi_sahne` 0,3333 (0,3741).

## 27 Aralık 2026, 15:15 · İngilizce tarif harfleri bozmuyor, iyileştiriyor

Harf sınavındaki Dotting Test istemlerinin 120'si İngilizce, 90'ı Türkçe ve **aynı 15 yazıyı** iki dilde de soruyor. Var olan sonuçlar dile göre ayrıldı:

| | Taban | 1. aşama | 2. aşama |
|---|---|---|---|
| İngilizce istem, harfi harfine doğru | 22/120 (%18) | 34/120 (%28) | **40/120 (%33)** |
| Türkçe istem, harfi harfine doğru | 6/90 (%7) | 16/90 (%18) | **22/90 (%24)** |
| Doğru harf, İngilizce / Türkçe | %85,2 / %82,3 | %89,1 / %87,1 | %91,0 / %88,2 |

- Beklediğimiz risk ("İngilizceye çevirince Türkçe yazı bozulur mu?") gerçekleşmedi, tersi çıktı. İstem kalıpları iki dilde aynı değil, fark kısmen kalıptan gelebilir.
- **Karar:** kullanıcı Türkçe yazar, yardımcı model İngilizce tarif yazar, tırnak içi Türkçe kalır. Ayrıca planlanan Türkçe/İngilizce karşılaştırmasına gerek kalmadı.

**Son eğitim, 1.000. adım** (768 px, EMA, doğrulama kümesi):

| | 0 | 500 | 1.000 |
|---|---|---|---|
| Türkçe tarif ile taban modelin İngilizce cevabı arasındaki fark (`val_pd12m_tr`) | 0,00679 | 0,00545 | **0,00385** (−%43) |
| `yazi_sahne` | 0,3741 | 0,3537 | **0,3411** |
| `text_tr` | 0,1961 | 0,1499 | **0,1171** |

**Konu hakemi hazır** (yarınki sınav için): Qwen3.5-9B görseli görüp şıklı soruya cevap veriyor. 128 gerçek fotoğrafta doğru şıkkı %76 seçti, doğru şık yokken %91 "hiçbiri" dedi;
"van kedisi" denemesinin 9 görselinde gözle verdiğimiz karara uydu. Evet/hayır sorusu işe yaramadı: gerçek fotoğrafların üçte ikisini reddetti. Mutlak not için değil, modelleri karşılaştırmak için.

## 27 Aralık 2026, 13:15 · Harf sınavı bitti, son eğitim başladı

2. aşama modeli, 900 görselin tamamı (1024 px, 30 adım, kendi okuyucumuz; okuyucunun insanla uyumu %91,7, yanıldığında çoğunlukla doğruyu yanlış sayar):

| Model başına 300 görsel | Taban | 1. aşama | 2. aşama |
|---|---|---|---|
| Harfi harfine doğru | 31 (%10) | 74 (%25) | **97 (%32)** |
| Kendi listemiz, eğitimde hiç geçmeyen yazılar (90) | 3 (%3) | 24 (%27) | **35 (%39)** |
| Dotting Test (210) | 28 (%13) | 50 (%24) | **62 (%30)** |
| Doğru harf | %83,5 | %88,1 | **%90,1** |
| `ı` doğru | %45 | %61 | **%71** |
| Yalnız tek harfi yanlış | 36 | 92 | 79 |

- Karşılaştırma ölçüsü artık bu: son eğitimin modeli aynı 300 istemle sınanacak, ayrıca aynı istemlerin İngilizcesiyle.
- Yanlış 203 yazının 79'unda tek harf bozuk. En sık `ı → i` (95 kez), düşen `ı` (26), `i → ı` (22), düşen `i` (19), `â → ä` (16).
- Son eğitimin verisi: 11.035 yazı sahnesi, 3.000 düz yazı, 5.885 kültür görseli, 10.000 PD12M çifti. Yazı ve kültür görsellerinin İngilizce tarifi de girdi.

## 27 Aralık 2026, 12:00 · Anlık durum

| İş | Durum | Biter (TR) |
|---|---|---|
| 2. aşama modelinin harf sınavı (L40S) | 900 görselin 833'ü çizildi | 27 Aralık ~13:00 |
| 10.000 yeni yazı sahnesi (2 × T4) | 4.433'ü hazır | 27 Aralık ~14:30 |
| Tariflerin İngilizcesi (T4) | yazılı görseller bitti, kültür görselleri sürüyor | 27 Aralık ~14:30 |
| **Son eğitim, 1. kısım** (768 px, 48 bin görsel) | verisi hazırlanıyor, ~13:00'te kendiliğinden başlar | 27 Aralık ~21:30 |
| **Son eğitim, 2. kısım** (1024 px, 36 bin görsel) | sırada | 28 Aralık ~11:00 |
| Yeni modelin sınavı; gerekirse kısa ek eğitim | sırada | 28-29 Aralık |
| Model kartı, örnek görseller, yedek | sırada | 30 Aralık |
| Hugging Face'te yayın | Halil'in onayıyla | 31 Aralık - 1 Ocak |

**Harf sınavı, ara sonuç** (2. aşama modeli; bozuk tırnaklı veriyle eğitilmişti, bir alttaki kayıt):

| 5 bölümün 4'ü, model başına 240 görsel | Taban | 1. aşama | 2. aşama |
|---|---|---|---|
| Harfi harfine doğru | 26 (%11) | 62 (%26) | **79 (%33)** |
| Kendi listemiz, eğitimde hiç geçmeyen yazılar (72) | 3 (%4) | 19 (%26) | **28 (%39)** |
| Dotting Test (168) | 23 (%14) | 43 (%26) | **51 (%30)** |
| Doğru harf | %83,7 | %88,1 | **%90,4** |
| `ı` doğru | %45 | %63 | **%73** |

- İlk iki bölümde 2. aşamanın katkısı sınırlı görünüyordu; 240 görselde fark netleşti: tam doğru yazı 62 → 79.
- Son eğitim başlayınca kendi kendine yürür: 768 px bitince 12 istemlik ara görseller (taban, 2. aşama, yeni) üretilir, sonra 1024 px'e geçer.
- Büyük kart kapanınca kendi makinelerimizde görsel üretemeyiz. Deneme sayfası için Hugging Face ZeroGPU uygun:
  30 günden eski ücretsiz hesap 2 sayfa açabiliyor, sayfa başına 48 GB'lık kart payı var ([belge](https://huggingface.co/docs/hub/spaces-zerogpu)). Yayınla birlikte, onayla.

## 27 Aralık 2026 · Son eğitimden önce: bir veri hatası, iki ölçüm

**Veri hatası (bizim).** Halil eğitim kodunu Antigravity'ye denetletti; iddialar gerçek veride sayıldı.

| Bulgu | Sayım | Karar |
|---|---|---|
| `clean_caption` tarifin başındaki ya da sondaki tırnağı tek taraflı siliyor | `text_tr` görsellerinin %50'si, `yazi_sahne`'nin %42'si: `Hoş geldiniz" yazan tabela` | Düzeltildi, 3.666 tarif onarıldı. Bozuk tırnaklı kayıt artık eğitimi durdurur |
| İngilizce tarif payı ayardaki %15 değil | 1. aşama %7,8, 2. aşama %5,9: yalnız `pd12m_tr`'de İngilizce var | Yazı ve kültür görsellerine de İngilizce tarif |
| Uzun tarif kesilirken görseldeki yazı düşebilir | `pd12m_tr` tariflerinin %0,7'si; yazılı görsellerde hiç | Tırnaklı kısım artık kesilmez |
| Genel görüntüyü koruyan bir şey yok | aşağıdaki ölçüm doğruladı | Taban modelin cevabıyla eğitim |
| Öneri: `logit_normal` ince ayrıntıyı artırır | tersi: shift 6 ile σ<0,3'ün payı %6,7'den %0,4'e düşer | Yazılı görsellerde shift 3 ile birlikte: σ 0,3-0,85'in payı %42 → %71 |

Bugünkü sınav sonuçları bu hatalı veriyle eğitilmiş modele ait. Hatanın kaça mal olduğu ölçülmedi.

**Ölçüm 1: Türkçe anlama açığı.** Aynı gürültülü görselde Türkçe tarifle verilen cevap, İngilizce tariftekinden ne kadar uzak?
0 = aynı, 1 = Türkçe tarif boş istem kadar işe yarıyor. 24 doğrulama görseli (PD12M), 1024 px.

| Gürültü (σ) | Taban | 1. aşama | 2. aşama | 2. aşamanın İngilizcede tabandan uzaklığı |
|---|---|---|---|---|
| 0,95 (kompozisyon) | 0,51 | 0,36 | 0,38 | **6,9** |
| 0,8 | 0,71 | 0,63 | 0,65 | 1,1 |
| 0,5 (ayrıntı) | 0,76 | 0,64 | 0,63 | 1,1 |

- Taban model Türkçe tarifin yarısından fazlasını kaçırıyor. 68 bin görsellik eğitim bu açığı ancak biraz kapattı: "van kedisi → minibüs"ün sayısal hâli.
- Son sütun, eğitimin genel görüntüyü ne kadar değiştirdiği (birim: tarifin toplam etkisi). Kompozisyon aşamasında tabandan çok uzaklaşmışız;
  ebru karşılaştırmasında sıfır modelin daha akıcı durmasıyla uyumlu.

**Ölçüm 2: `ı`/`i` kayıpta görünüyor mu?** Aynı görsel, doğru tarif ve ı↔i değiştirilmiş tarif (16 sahne).
2. aşama doğru yazımı en iyi σ 0,7'de (%75) ve 0,3'te (%81) ayırıyor; taban model hiçbir düzeyde ayıramıyor (%25-56). Kayıptaki fark en çok **%0,05**: nokta görselin binde biri.

**Son eğitimin düzeni** (dal `son-egitim`, `scripts/son.sh`):

- Sıfırdan, yalnız açık lisanslı ve kendi ürettiğimiz görseller. 768 px'te 48 bin, ardından 1024 px'te 36 bin görsel.
- Yazılı görsel payı %16-22'den **%47**'ye; sahne sayısı 4 binden ~14 bine.
- `pd12m_tr`'de hedef fotoğrafın kendisi değil, **taban modelin İngilizce tarife cevabı**. Model Türkçeyi böyle öğrenir, kendi çizimini de korur. Boş istemde de hedef taban modeldir.
- Yazının olduğu bölge (RapidOCR ile bulundu) kayıpta 4 kat ağırlıklı: yer payı ~%20, kayıptaki payı ~%50.
- Yazı ve kültür görsellerinin İngilizce tarifi Qwen3.5-9B ile çevrildi. Kültür konularının karşılıkları elle yazıldı: model "kestaneci"yi kuş, "ebru"yu cam boyama sanmıştı.

## 27 Aralık 2026 · Ebru üstüne "ebruli" yazma: bu görevde üstünlüğümüz yok

![Üstte eğitilmemiş Z-Image, altta Ebruli; iki Türkçe, iki İngilizce istem](docs/img/ebru-yazi.webp)

Aynı istem, aynı tohumlar (42, 7), 1024 px, 30 adım; sağda Türkçe istemin İngilizcesi.

- **Yazı:** ikisi de "ebruli"yi doğru yazıyor (Z-Image bir denemede i'nin noktasını bozdu). Kelimede ı, ğ, ş olmadığı için fark çıkmıyor.
- **Türkçe istem:** ikisi de ebru çizmiyor. Z-Image suluboya dalga, Ebruli çiçekli ve çinili desen yapıyor.
- **İngilizce istem:** ikisi de gerçek ebru çiziyor. Z-Image'ınki daha akıcı, bizimki daha kalabalık; bu iki örnekte güzellikte önde değiliz.
- Türkçeden İngilizce tarife geçmenin gereği burada da görüldü. Asıl eğitimde görsel güzelliğinin gerilemediği de ölçülmeli.

İkinci deneme, `"Günaydın Halil"` yazan neon ve ahşap tabela: sahne ve ışık iyi, ama ikisinde de "Günaydin" yazıldı ([görsel](docs/img/gunaydin.webp)).

## 27 Aralık 2026 · "van kedisi" → sarı minibüs

![Dört istem](docs/img/van-kedisi.webp)

Halil'in isteğiyle denendi (2. aşama, 1024 px, 30 adım, aynı tohum):

| İstem | Sonuç |
|---|---|
| van kedisi | sarı minibüs; eğitilmemiş model de aynısını çiziyor |
| Van kedisi, bembeyaz uzun tüylü, bir gözü mavi bir gözü kehribar… | iki tohumda da kedi değil (civciv ve kobay arası); eğitilmemiş model kuğu çizdi |
| Bembeyaz uzun tüylü **bir kedi**, bir gözü mavi bir gözü kehribar… | kedi; ama iki gözü de mavi |
| A Turkish Van cat with long pure white fur, one blue eye and one amber eye… | iki tohumda da tam istenen kedi |

- **"Taban model Türkçeyi zaten anlıyor" tespitimiz fazla iyimserdi.** İlk sekiz istem kolay sözcüklerdendi. "kedi" anlaşılıyor, "kedisi" anlaşılmıyor; "Van" araç sanılıyor.
- Görsel eğitimi bunu düzeltmedi. Aynı bilgi İngilizce verilince model doğru çiziyor, yani bilgi modelde var, Türkçeden oraya köprü eksik.
- **Sonuç:** istem genişletici görsel modeline İngilizce tarif vermeli; tırnak içindeki Türkçe yazı aynen kalmalı. Denenmeden önce ölçülecek: İngilizce tarifte harf doğruluğu düşüyor mu?
- Semazenin hiç çizilmemesinin nedeni de büyük olasılıkla bu.

## 27 Aralık 2026 · 2. aşama bitti, harf sınavının ilk iki bölümü

**2. aşama** 00:43 UTC'de tamamlandı (4.000 adım). Son ölçüm en iyisi: toplam 0,3483, `yazi_sahne` 0,2926, `text_tr` 0,0513. `text_tr` en düşük değerini 2.500. adımda
görmüştü (0,0500). Sınavda son hâl kullanılıyor.

**Harf sınavı, ara sonuç** (5 bölümün 2'si; model başına 120 görsel, 1024 px, 30 adım, kendi okuyucumuz):

| | Taban | 1. aşama | 2. aşama |
|---|---|---|---|
| Harfi harfine doğru | 14 (%12) | 33 (%28) | 34 (%28) |
| Kendi listemiz, eğitimde hiç geçmeyen yazılar (36) | 2 (%6) | 10 (%28) | 14 (%39) |
| Dotting Test (84) | 12 (%14) | 23 (%27) | 20 (%24) |
| Doğru harf | %84,1 | %88,4 | %89,9 |
| `ı` doğru | %48 | %65 | %72 |

![Üstte taban model, altta 2. aşama; eğitimde geçmeyen yazılar](docs/img/harf-sinavi.webp)

- Tabana göre açık ilerleme var: uydurma yazılar kayboldu, tam doğru yazı iki katından fazla.
- **2. aşamanın katkısı sınırlı.** Harf doğruluğu arttı, tam doğru yazı sayısı artmadı. Kendi listemizdeki artış 36 görselde, kesin sayılmaz.
- Kalan hata çoğunlukla bir iki harf: `ı → i`, düşen ya da yinelenen harf ("Bölünmüş" → "Bölüniş", "Büyükşehir" → "Büykkheir").

## 26 Aralık 2026 · Harf okuyucu hazır: insanla %91,7 uyum

PaddleOCR-VL-1.8 üzerine LoRA (r=16, 1.500 adım), iki T4'te iki öğrenme hızıyla. Sınav: Dotting Test'in insan etiketli 1.055 görseli; soru "yazı doğru mu".

| Okuyucu | Uyum | Doğruyu kaçırdı | Yanlışa doğru dedi |
|---|---|---|---|
| lr 2e-4 | %90,7 | 90 | 8 |
| lr 3e-4 | %90,8 | 92 | 5 |
| **biri "doğru" derse** | **%91,7** | 77 | 11 |
| ikisi de "doğru" derse | %89,9 | 105 | 2 |

- Önceden konan %90 sınırı geçildi: harf sınavı bununla yapılacak, kural "ikisinden biri tam okursa doğru".
- Taraflı: insanın doğru dediği oran %41,3, okuyucunun %35,1. Sonuçlar olduğundan biraz düşük çıkar.
- En çok kaçırılanlar alışılmadık diziler: "adâbımuâşeret", "ı i İ I".

## 26 Aralık 2026 · 2. aşama, 1.000. adım: önce / sonra

![Solda taban model, sağda 1. aşama](docs/img/karsilastirma.webp)

12 istem taban, 1. aşama ve 2. aşamanın 1.000. adımıyla çizildi (aynı tohum, 1024 px, 30 adım). Yazılar büyütülüp harf harf okundu:

| İstenen | Taban | 1. aşama | 2. aşama, 1.000. adım |
|---|---|---|---|
| Çiğdem'in Fırını | Çiğdem'in Firini | **doğru** | Çığdem'ın fırını |
| Işıltılı Günler | Işltili Ģünler | Işıltılı Ģünler | Işıltılı Ģünler |
| Işıklı Şehir | Işkli Şehir | Işikli Şehir | Işikli Şehir |
| Sığırcık Köyü | Sigircik Köọy | Siği cik köj… | Sigĭrcık köjy |
| Çığırtkan | ÇİRTKAN | Çiğrtkan | Çiğrtkan |

- **2. aşama harfleri gözle görülür biçimde düzeltmedi**, bir yazıyı da bozdu. Harf kayıpları düşüyor ama beş örnek karar için az: 300 istemlik sınav bekleniyor.
- Semazen üç modelde de yok: istemdeki kelime anlaşılmıyor. İstem genişletici "beyaz tennureli, dönen derviş" diye açtığında denenmeli.
- Çayda tabak ve gün batımı kayboldu; istemdeki ayrıntılara uyma izlenmeli.

## 26 Aralık 2026 · 2. aşama başladı, istem modelinin 2. turu, harf okuyucu

**2. aşama** 14:50 UTC'de L40S'te başladı: 1024 px, 4.000 adım, 1. aşamanın 4.500. adımından devam. Kod `asama-2` dalında (PR #7), sunucuda `~/ebruli-a2`.
Tahmini bitiş ~00:45 UTC.

| Kaynak | Pay | Görsel |
|---|---|---|
| `pd12m_tr` | %44 | 9.000 |
| `yazi_sahne` | %16 | 3.998 |
| `itu_long` | %12 | 3.000 |
| `commons` + `commons_ara` | %18 | 5.414 |
| `text_tr` | %6 | 1.500 |
| `ebru` | %4 | 471 |

| Adım | Toplam | `yazi_sahne` | `text_tr` | `commons_ara` | `ebru` | `pd12m_tr` | `itu_long` |
|---|---|---|---|---|---|---|---|
| 0 | 0,3527 | 0,3070 | 0,0562 | 0,4286 | 0,2990 | 0,3620 | 0,4487 |
| 500 | 0,3501 | 0,3010 | 0,0520 | 0,4269 | 0,2987 | 0,3617 | 0,4408 |
| 1.000 | 0,3503 | 0,2985 | 0,0512 | 0,4309 | 0,2979 | 0,3630 | 0,4401 |

(1. aşamayla karşılaştırılamaz: çözünürlük, açıklamalar ve doğrulama kümesi farklı.)

**Açıklamalar:** Magibu Melez 5.885 kültür ve ebru görselinin 5.822'sine görsele özgü açıklama yazdı (%99).

**İstem modeli 2. tur** (10.418 çift): a2 **44/50**, tırnaklı yazı **15/15**; b2 43/50, 15/15; c2 42/50, 15/15. Aradaki fark küçük, a2 ile sürülüyor. Semazene kılıç verme, bayram sofrasına Noel ağacı koyma gitti.

**Harf okuyucu gerekiyor.** İnsan etiketli görsellerde uyum: Magibu Melez %68, PaddleOCR-VL-1.8 %70, (veri setindeki) Gemini %93. İki T4'te PaddleOCR-VL üzerine
kendi Türkçe harf LoRA'mız eğitiliyor. Başlangıçta sentetik görsellerin %42'sini, gerçekçi sahnelerin %50'sini tam okuyor.

**Harf sınavı sıraya alındı.** 2. aşama bitince L40S taban, 1. aşama ve 2. aşama için 300'er görseli (1024 px, 30 adım) kendiliğinden üretir. Beş karışık
parçada ilerler: ilk parça bitince (~1,5 saat) üç model aynı 60 istemi çizmiş olur; tamamı ~7,5 saat. Bulunan veri kusuru: Dotting Test'in 555 satırında istem
alanı boş, listeden çıkarıldı (`harf-okuyucu` dalı); gerçek liste 210 istem.
Toplam kayıp 500 ile 1.000 arasında yatay, harf kayıpları düşüyor; "en iyi" kayıt bu yüzden çok erken bir adımda kalabilir. Sınav, son hâl %1'den kötü
değilse son hâli kullanır.

## 26 Aralık 2026 · 1. aşama 4.500. adımda bitirildi, 2. aşamanın verisi

**1. aşama erken kesildi** (12:31 UTC). Kazanç yavaşlamıştı: 3.000 → 4.500 arası %0,41, önceden konan %0,5 sınırının altında. Kalan 5.500 adımın ~7 saati yeni
veriye harcanacak. En iyi kayıt `outputs/lora-768/best` (4.500. adım).

| Adım | Toplam | `pd12m_tr` | `itu_long` | `commons` | `text_tr` |
|---|---|---|---|---|---|
| 0 | 0,4075 | 0,4214 | 0,4367 | 0,3870 | 0,1926 |
| 3.000 | 0,3657 | 0,3850 | 0,3985 | 0,3499 | 0,0704 |
| **4.500** | **0,3642** | 0,3838 | 0,3970 | 0,3472 | 0,0665 |

**Yeni veri**

- **`ebru`: 15 yerine 471 gerçek ebru.** Türkçe adlı kategori 21 dosyaydı; aynı sanatın kâğıtları Wikimedia'da "marbled paper" altında türlerine ayrılmış
  duruyor (taraklı, bülbül yuvası, battal, dalgalı). Teknede yapılan laleler de var.
- **`commons_ara`:** 99 konuda aramayla ~1.500 kültür görseli (cezve, simit, zeybek, mehter…); toplama sürüyor. Arama servisi sık sık "yoğunum" diyor.
- **`yazi_sahne`:** 3.998 gerçekçi yazı sahnesi, 2.271 farklı yazı, 82 yazı tipi dosyası. Üç saatte iki T4'te üretildi.

**Magibu Melez L40S'te çalışıyor** (vLLM). Ortam diske sığmadığı için bellekte (`/dev/shm`) kuruldu. Öğrenilenler:

- JSON şeması zorlanınca tırnaklı yazıda takılıyor: 60 görselin 18'i yarım kaldı. Düz iki satır istemek sorunsuz.
- Konu istemde tırnakla verilince model onu görselde yazan bir metin sanıyor. Tırnaksız veriliyor, yine yazarsa temizleniyor.
- Ölçülen hız 2,3 görsel/sn (280 görsel token'ı, 64 istek). Karttaki 426 token/sn metin içindir; görselde istem işleme darboğaz.

**T4'te Z-Image çalışmıyor:** fp16 taşıyor (görsel simsiyah), bf16 16 GB'a sığmıyor. Harf ölçümünün görselleri L40S'te üretilecek.

## 26 Aralık 2026 · İstem modeli: 1. tur bitti

Bilge-9B-base, 4 bit LoRA, 3.819 çift, T4'te ~1 saat. Üç ayar üç T4'te yan yana eğitildi; hepsi doğrulama kaybı iyileşmeyince kendiliğinden durdu.
Sınav: eğitimde olmayan 50 istem (`configs/istem_50.txt`), tek deneme.

| Model | Doğrulama kaybı | Kullanılabilir tarif | Tırnaklı yazı aynı |
|---|---|---|---|
| Eğitilmemiş Bilge | 3,212 | 1 / 50 | 0 / 15 |
| **a:** r=16, lr 1e-4 | 2,350 | **42 / 50** | 14 / 15 |
| b: r=16, lr 2e-4 | 2,346 | 41 / 50 | 13 / 15 |
| c: r=32, lr 1e-4 | 2,350 | 39 / 50 | 15 / 15 |

- "ebru lale" → "Canlı mavi ve mor tonlarında, merkezinde kırmızı ve sarı detaylı büyük bir lale ebrusu. Arka plan, ebru teknesinin doğal tonlarına uygun…"
- `"GÜLÜMSE" yazan neon` → "Yağmurlu bir sokakta neon tabela, üzerinde turkuaz ışıklı harflerle "GÜLÜMSE" yazısı…"
- Farklar gürültü düzeyinde; a kullanılıyor. Tek başına da yeterli: bozuk çıkarsa üç kez denenir, yine olmazsa kullanıcının istemi aynen kalır.
- **Neredeyse yanlış karar veriyorduk:** ilk sınavda a yalnız 14/50 aldı, tırnaklı yazı 0/15'ti. Neden, Bilge'nin `generation_config.json` dosyasındaki
  `repetition_penalty: 1.1`: istemdeki harfleri de cezalandırıp "Işıklı Köşk"ü "İşikli Konak" yapıyordu. Kapatınca aynı LoRA 42/50'ye çıktı.
- **Eksik:** kültür bilgisi. Semazene kılıç, bayram sofrasına Noel ağacı ekledi; eğitim çiftleri genel görsellerden. İkinci turda kültür görsellerinin
  Melez açıklamaları eklenecek ve "huzurlu ve kartpostallık bir atmosfer" gibi çizilemeyen dolgu (çiftlerin %39'unda vardı) temizlenecek.

## 26 Aralık 2026 · 2.000. adım: önce / sonra

![Solda taban model, sağda 2.000. adım](docs/img/adim-2000.webp)

Her çiftte solda eğitilmemiş Z-Image, sağda LoRA (aynı istem, aynı tohum, 30 adım).

- **Düzelen:** cezve artık cezve (tabanda çaydanlık), İznik tabağı mavi-kırmızı, "Fırını" doğru yazıldı, "beyaz zemin" istemi harfiyen uygulandı.
- **Düzelmeyen:** "Işıklı" → "Işiki", "Çiğdem'in" → "Çiğdem'ın", ebru hâlâ kağıda çizilmiş çiçek (verimizde 15 ebru görseli var).

| Adım | Toplam | `pd12m_tr` | `itu_long` | `commons` | `text_tr` |
|---|---|---|---|---|---|
| 0 | 0,4075 | 0,4214 | 0,4367 | 0,3870 | 0,1926 |
| 500 | 0,3750 | 0,3927 | 0,4100 | 0,3572 | 0,0967 |
| 1.000 | 0,3711 | 0,3896 | 0,4042 | 0,3534 | 0,0869 |
| 1.500 | 0,3686 | 0,3874 | 0,4017 | 0,3529 | 0,0771 |
| 2.000 | 0,3679 | 0,3870 | 0,4011 | 0,3502 | 0,0754 |

Kazanç yavaşlıyor. 3.000 ile 4.500 arası iyileşme %0,5'in altında kalırsa 1. aşama 5.000. adımda kesilip yeni veriyle 2. aşamaya geçilecek.

## 26 Aralık 2026 · Eğitim sürerken boşta duran makineler

**Üç T4 (Devin).** Her Devin oturumunda bir T4 var; 30 dakika işlem görmeyince kutu uyuyor, uyanınca süreçler ölüyor. Bu yüzden her iş kaldığı yerden sürecek
biçimde yazıldı (`scripts/t4.sh`).

**İstem modelinin verisi** (PR #2). 4.000 uzun açıklama → {kısa istem, ayrıntılı tarif}. Yazan: Kıvılcım-9B, Q4.

| Yer | Hız |
|---|---|
| halley, 3 çekirdek, en düşük öncelik | 12 sn / çift |
| T4, 8 istek yan yana | 0,85 çift / sn |

- Elenen %12. Nedenler: kaynakta olmayan içerik, tırnaklı yazının değişmesi, "gösteriyor / muhtemelen" kalıpları.
- **Ders:** iş önce Mihenk'in canlı model sunucusunda çalıştırıldı ve kullanıcı yanıtları 0,2 sn'den 20 sn'ye çıktı. Birkaç dakikada fark edilip durduruldu.
  Canlı sunucuda toplu iş çalıştırılmaz; ayrı ve en düşük öncelikli kopya açılır.
- Bilge-9B-base T4'te denendi: 4 bit, fp16, tepe 8,8 GB, 16 örneklik adım 7-9 sn. 20 adımda kayıp 3,33 → 2,80, taşma yok. Tam eğitim ~1,5 saat.

**Gerçekçi yazı görselleri** (PR #3). Blender ile tabela, neon, kitap, kupa, afiş… Yazı kesin doğru, ışık ve perspektif gerçek. T4 başına ~3,3 sn / görsel;
hedef 4.000 görsel, 2. aşamada kullanılacak.

- Bulunan veri hatası: küçük harfi büyük biçimde çizen yazı tiplerinde "i" noktasız "I" görünüyordu. 1. aşamadaki `text_tr`'de bu yazı tipleri yok, etkilenmedi.

**Melez planı değişti:** vLLM için hazırlanmış sürüm ([magibu-melez-vllm-4bit](https://huggingface.co/alibayram/magibu-melez-vllm-4bit)) kartına göre L40S'te 64 istekle
426 token/sn veriyor; 3 bin görsel yarım saatlik iş. T4'e sığmıyor, 1. aşama bitince L40S'te çalışacak.

## 26 Aralık 2026 · 1. aşama: ilk rakamlar

- Latent hazırlığı 40 binin tamamında hatasız bitti; eğitim ~06:40 UTC'de ilk adımlarını attı. 36 293 eğitim, 707 doğrulama örneği.
- Hız 1,8 görsel/sn (ölçümde 1,89), tepe bellek 40,4 GB, boş disk 17 GB. Tahmini bitiş ~20:00 UTC.
- **Başlangıç doğrulama kaybı** (eğitilmemiş model; karşılaştırma bununla yapılacak):

| Toplam | `pd12m_tr` | `itu_long` | `commons` | `text_tr` |
|---|---|---|---|---|
| 0,4075 | 0,4214 | 0,4367 | 0,3870 | 0,1926 |

- Canlı özet: https://bilgeai.info.tr/ebruli.json (3 dakikada bir; yalnız sayılar, herkese açık).

## 26 Aralık 2026 · 1. aşama eğitim başlatıldı

- 05:33 UTC'de L40S'te başladı: önce 40 bin görselin 768 px latent hazırlığı (~11 görsel/sn, ~1 saat), sonra 10 bin adım LoRA (~12 saat, hız ölçümünden).
- Ayar `configs/lora_768.yaml`, kod `251069b`. Çıktı sunucuda `~/Ebruli/outputs/lora-768/`: `konsol.log` (her şey), `log.jsonl` (kayıp ve doğrulama), `best/`.
- İzleme: `ssh ebruli "tail -f Ebruli/outputs/lora-768/konsol.log"`. Durdurma: `tmux kill-session -t egitim`; aynı komutla kaldığı yerden sürer.
- `commons` açıklamaları kalıp halindeyken başlandı. Örnekler ortalama ~3 kez görülecek; ezberleme riski düşük ama kültür konularında kazanç sınırlı kalabilir.
  Açıklamalar 2. aşamadan önce Magibu Melez ile yazılacak (PLAN.md).
- Eğitim sürerken `main` sunucuya geçmez, bitince geçer.
- `itu_short` latentleri de hazırlanıyor ama eğitimde ağırlığı 0: ~1 GB ve birkaç dakika boşa gidiyor.

## 26 Aralık 2026 · CI/CD

- PR + yazar dışında birinin onayı + yeşil denetim → kendiliğinden `main` → birkaç dakikada GPU sunucusu (halley'deki `ebruli-yayin.timer`).
- Denendi: sunucuya geçiş çalışıyor, onaysız PR birleşmiyor. **Onaylı birleşme henüz denenmedi**, PR #1 bunun için bekliyor.
- Ücretsiz GitHub planında özel repoda dal koruması yok: kural teknik olarak zorlanmıyor.

## 26 Aralık 2026 · İlk veri toplandı, elle bakıldı

- Toplandı: `pd12m_tr` 26 bin, `text_tr` 4 bin, `commons` 3 bin, `itu_short` 3 bin. Disk 29 GB boş.
- `itu_long` çökmüştü: bazı satırlarda açıklama yok (yalnız soru-cevap). Düzeltildi, yeniden toplanıyor.
- `itu_short` eğitimden **çıkarıldı** (ağırlık 0). Açıklamalar görseldeki yazıyı da çevirmiş: kolyede "FAITH" yazarken açıklama "İNANÇ" diyor.
  Bu, düzeltmek istediğimiz hatayı öğretir. Ayrıca telifli film kareleri içeriyor.
- `commons` görselleri iyi, açıklamaları zayıf: 3 bin görselde yalnız 35 farklı ilk açıklama var. Görsele özgü açıklama yazılmalı.
- Örneklere göz atma 15 görselle sınırlı; PLAN.md'deki 200 örneklik okuma hâlâ yapılmadı.

## 26 Aralık 2026 · Altyapı kuruldu, L40S'te uçtan uca çalıştı

**Yapıldı**

- Veri toplama, latent önbelleği, LoRA eğitimi, örnekleme. 22 test geçiyor.
- L40S'te gerçek Z-Image ile deneme: veri → latent → 30 adım → görsel. Kaldığı yerden sürme ve bir aşamanın LoRA'sıyla
  diğerini başlatma da denendi.
- 1. aşama verisinin toplanması sunucuda başlatıldı (`tmux attach -t veri`, `data/collect.log`).

**Taban model Türkçeyi zaten anlıyor**

![Eğitilmemiş Z-Image](docs/img/taban-model.webp)

Yukarıdakiler **eğitilmemiş** Z-Image'dan (20 adım). İstemler Türkçe, `sample.py` içinde. Çay ve Kapadokya doğru; "Işıklı" → "Işkli",
"Fırını" → "Firini", ebru ve cezve yanlış, İznik tabağında mavi yok. Bu yüzden ağırlık Türkçe yazıya ve kültüre verildi.

**Hız** (`scripts/bench.py`, LoRA r=64, metin kodlayıcı GPU'da, karışık en-boy ve açıklama boyu)

| Ayar | görsel/sn | tepe bellek |
|---|---|---|
| 1024 px, 4'lü yığın, tam checkpointing (ilk sürüm) | 0,30 | 34,2 GB |
| 1024 px, tek tek | 0,47 | 24,9 GB |
| 1024 px, tek tek + derleme, pay 0,2 | 0,91 | 30,8 GB |
| **1024 px, tek tek + derleme, pay 0,4** | **0,97** | **37,0 GB** |
| 768 px, tek tek + derleme, pay 0,4 | 1,75 | 30,8 GB |
| **768 px, tek tek + derleme, pay 1,0** | **1,89** | **41,0 GB** |

Öğrenilenler:

- Yığındaki açıklamalar farklı uzunlukta olunca dikkat maskesi oluşuyor ve flash attention kapanıyor. Tek tek geçirmek hem hızlı hem az bellek.
- `torch.compile` aynı kod için en çok 8 sürüm tutuyor. Z-Image'da bu sınır aşılıyor ve torch **sessizce** derlemesiz yola düşüp
  belleği taşırıyor. Sınır yükseltildi, aşılırsa hata veriyor.
- Derleme ile gradient checkpointing birlikte `CheckpointError` veriyor. Yerine `activation_memory_budget` kullanılıyor.

**Veri bulguları**

- TurkishFoods-25 elendi: 9 168 görselin hepsi 512 px'ten küçük.
- Commons için tahmin edilen kategori adlarının yarısı yoktu; liste API'den doğrulanarak yeniden kuruldu.
- Wikimedia özgün boy dosyayı otomatik indirmeye kapatıyor (429, 10 dk bekletme). Yalnız 1280 ve 960 px'lik küçültülmüş sürümler alınıyor.

**Denenmedi**

- Kalite kazancı: 30 adım bir şey öğretmez, yalnız kodu sınar. Doğrulama kaybı değişmedi (0,408), beklenen de bu.
- Uzun eğitim, `itu_*` kaynaklarının tamamı, tam (LoRA'sız) ince ayar.
