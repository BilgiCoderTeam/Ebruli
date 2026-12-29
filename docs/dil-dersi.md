# Dil parçasının dersleri

Dil parçası, Z-Image'ın kendi metin kodlayıcısına (Qwen3-4B) takılan LoRA'dır: kısa Türkçe isteği İngilizce tarife çevirir. Kod `harf-ciftleri` dalında: `scripts/dil_egit.py`, `ad_ciftleri.py`, `sozcuk_ciftleri.py`. Hepsi yalnız metin; hiçbir kişinin görseli kullanılmaz.

| Ders | Ne öğretti | Sonuç |
|---|---|---|
| `dil` | PD12M açıklamaları ve Türkçe çevirileri, 6.000 adım | istek anlaşılmaya başladı |
| `dil2` | düzeltilmiş çeviriler | kültür bozuldu ("bayram" → Noel), alınmadı |
| **`dil3`** | kültür payı %40, 1.500 adım | **2.5.0'daki parça** |
| `dil4` | 2.578 bilinen kişinin adı ve işi, sıradan adlar | aşağıda, alınmadı |
| `dil5` | sözcükler, yazım hatası, meslek uydurmayan adlar | 29 Aralık gecesi eğitiliyor |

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
