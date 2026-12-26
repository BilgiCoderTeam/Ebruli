# Görevler

1. aşama eğitim GPU'yu ~12 saat meşgul ediyor (26 Aralık 2026). Aşağıdakilerin hiçbiri GPU beklemez.

**Nasıl alınır:** Yapacağın görevin *Kim* sütununa adını yaz, dal aç, bitince PR aç. Kutuyu PR ile birlikte işaretle.

## Kod

| | Görev | Bitti sayılması için | Kim |
|---|---|---|---|
| [x] | **1. Gerçekçi yazı görselleri.** (PR #3, onay bekliyor) `text_tr` şu an düz zeminde. Tabela, dükkân camı, afiş, kitap kapağı, tişört üstünde perspektifli ve gölgeli Türkçe yazı | Yeni kaynak `sources.py`'de, testi var, 20 örnek PR'a eklendi, yazı her örnekte doğru ve okunur | |
| [ ] | **2. Harf doğruluğu ölçümü.** [dotting-test](https://huggingface.co/datasets/fge-auto/dotting-test) istemleriyle görsel üret, OCR ile oku, hedef yazıyla karşılaştır. `ı/i`, `İ/I`, `ğ`, `ş` ayrı sayılsın | `ebruli` komutu tablo basıyor. OCR'ın kendi hatası, doğru yazılı `text_tr` görselleriyle ölçülüp yazıldı | |
| [ ] | **3. İstem zenginleştirici.** (PR #2, Bilge-9B-base ile eğitiliyor) Kısa Türkçe istemi ayrıntılı tarife çevirir | 20 istemde önce/sonra metinleri; anlam kaymıyor, tırnak içindeki yazı aynen korunuyor | |
| [ ] | **4. Demo arayüzü taslağı.** İstem kutusu, boyut, tohum, taban modelle karşılaştırma | GPU olmadan sahte görselle açılıyor | |

Sıra: 1 → 2 → 3 → 4. İlk ikisi 2. aşama eğitimden önce gerekli.

## Veri ve inceleme (kod bilmek gerekmez)

**En çok işe yarayacak katkı: ebru fotoğrafı.** Elimizde 15 tane var, 2.000. adımda ebru hâlâ yanlış. Bir atölyeden izinle ~100 fotoğraf bunu çözebilir.

| | Görev | Nasıl | Kim |
|---|---|---|---|
| [ ] | **5. 100 kültür istemi** | `docs/istemler.md` dosyasına, her satıra bir istem. İnsan yazsın, yapay zekâya yazdırmayın: modelin bilmediği konuları bulmak istiyoruz. Örnek: "bayram sofrası", "zeybek oynayan efe", "Mardin taş evleri" | |
| [ ] | **6. 200 açıklama okuma** | `pd12m_tr`'den rastgele 200 kayıt. Çeviri yanlış, bozuk ya da görselle ilgisizse kimliğini ve nedenini `docs/aciklama-inceleme.md`'ye yaz. Yanlış oranı %10'u geçerse yeniden açıklama yazdırılır | |
| [ ] | **7. Eksik Wikimedia konuları** | Türk kültüründen Commons kategorisi öner. Kategorinin var olduğunu ve en az 10 görseli olduğunu kontrol et, bağlantısını yaz | |

## Bekleyenler

| | İş | Neyi bekliyor |
|---|---|---|
| [ ] | PR #1, #2 ve #3'ün onayı (onaylanan kendiliğinden birleşir) | Nulyx ya da ktarxhun |
| [x] | Bilge-9B-base ve Magibu Melez koşulları kabul edildi, giriş yalnız halley'de | Halil |
| [ ] | Kültür görsellerine Melez ile açıklama | 1. aşama eğitimin bitmesi |
| [ ] | 1. aşamanın taban modelle yan yana karşılaştırması | 1. aşama eğitimin bitmesi |
