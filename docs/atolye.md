# Ebruli Atölye

Davetli test üyelerinin tarayıcıdan Türkçe yazıp görsel çizdirdiği kapalı sayfa: https://ebruli.art/atolye/ (29 Aralık 2026'dan beri). Model sunucusunun kodu `urun` dalında: `src/ebruli/sunucu.py`.

## Nasıl çalışıyor?

Tarayıcı → kapı (davet, sınır, dosyalar) → model sunucusu (L40S). Model sunucusu yalnız kendi makinesini dinler.

1. İstek süzgeçten geçer (açık içerik, çocuk güvenliği, vahşet, nefret simgesi, sahte belge).
2. Dil parçası isteği İngilizce tarife çevirir; tarif de süzgeçten geçer.
3. 20 adımda çizilir, ara görüntüler sayfaya akar.
4. Yazı istendiyse yarıda okunur; yanlışsa baştan çizilir (en çok 4 deneme).
5. Dosyaya "yapay zekâ ile üretildi" bilgisi ve sürüm damgası eklenir.

| Sınır | |
|---|---|
| Üye başına aynı anda | 4 çizim |
| Üye başına günde | 360 çizim, 60 bildirim |
| Sırada | 24 istek |

İstekler ve çizimler saklanmaz. Yalnız üyenin "İncelemeye gönder" dediği görsel, isteği ve açıklamasıyla ekibe gelir; pencerede bu yazar.

## Hız (ölçüldü, L40S)

- Yazısız görsel ~14 sn, yazılı ortalama 28 sn (yeniden çizmelerle).
- **Paralel çizim beklemeyi azaltmıyor:** toplu geçişte görsel başına süre 1, 2 ve 4 görselde aynı (adımda geçiş başına 320 ms). Kart tek çizimde dolu. Dört istek sırayla 14, 27, 40 ve 55. saniyede bitiyor; paylaşılsa hepsi ~55. saniyede biterdi (hesap). Kod `urun` dalında duruyor, canlıya alınmadı.
- Sırayı kısaltacak şey daha az adım ya da ikinci kart. Tek çizimde doğru yazı: 30 adım 73, 20 adım 69, 14 adım 62, 10 adım 58 (100 yazı).

## İlk günün bildirimleri (29 Aralık, 20 bildirim)

| Sorun | Örnek | Düşünülen çözüm |
|---|---|---|
| İstenmeyen yazı (8) | saatin ortasına istekteki kelimeler | olumsuz istem; Türkçe isteğin tarife eklenmesini gözden geçirmek |
| Yanlış anlama | "Kapadoya" → kırkayak, "mızıka" → gayda, "kalemlik" → kalemtıraş | [dil dersi 5](dil-dersi.md) |
| Adları çevirme | "barış manço" → barış güvercini | dil dersi 5 ve Vikipedi'den ad tanıma (`src/ebruli/ad.py`, `urun` dalı) |
| Türkiye'ye özgü konu | Sivas kangalı, Galata Köprüsü | henüz yok; ad tanıma kısmen |
| Renk ve ayrıntı | hangi renk hangi eşyanın | henüz yok |

**Gerçek kişiler:** Yüz öğretilmez. Temel model dünyaca ünlü bazı kişileri zaten benzer çizebiliyor; herkese açılmadan önce bunun için ek süzgeç gerekir.
