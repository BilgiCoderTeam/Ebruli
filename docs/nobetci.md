# Kart nöbetçisi

Tek L40S iki iş yapar: Atölye ile Mihenk için çizer, kimse çizmiyorken eğitim koşar.

1. Bütün istekler nöbetçiye gelir (kartta 19100). Çizim sunucusu açıksa istek aynen geçer.
2. Eğitim sürüyorsa nöbetçi "dur" işareti yollar. Eğitim o anki adımı bitirir, kaydeder ve çıkar. Çizim sunucusu açılır, bekleyen istekler sırayla çizilir.
3. 10 dakika istek gelmezse çizim sunucusu kapanır, eğitim kaldığı yerden sürer. Sırada iş yoksa çizim sunucusu açık kalır.

**Ölçülen (30 Aralık 2026, canlı istekle iki kez):** eğitimin durması 19-24 sn, sunucunun açılması 30-42 sn. İlk istek 71 ve 75 saniyede çizildi, sonrakiler ~14 sn. Eğitim 19. adımda durdu, 19'dan sürdü, 21'de durdu.
Mihenk'te "ebruli" düğmesine basılınca ya da Atölye açılınca sunucu önceden uyandırılır: kullanıcı yazarken beklemenin bir kısmı geçer.

**Neden ikisi birlikte değil:** eğitim 35 GB, çizim sunucusu 32 GB istiyor; kart 46 GB. Makinenin RAM'i (30 GB) da birini bekletmeye yetmiyor.

- Kod: `scripts/nobetci.py` (`urun` dalı), sınaması `tests/test_nobetci.py`.
- İş eklemek: `~/nobet/isler/NN-ad.sh`. Kesilince sürebilen bir komut olmalı. Biten iş `biten/`, üç kez düşen `hatali/` klasörüne gider.
- Eğitimi durdurmak: `touch ~/nobet/DUR`. Durum: `curl localhost:19100/durum`. Günlük: `~/nobet/nobet.log`.

## Sıradaki işler: Türkiye dersi

2.6.0'ın en zayıf yanı Türkiye'ye özgü konular. Önceki genel eğitimde (`genel-1024`) bu fotoğrafların her biri ortalama bir kezden az görülmüştü. Yeni ders (`configs/turkiye_768.yaml`) 6.000'den fazla Türkiye fotoğrafını ~4 kez gösterir; genel konular taban modele, harfler tercih çiftlerine bağlı kalır.
Eksik konular (Galata Köprüsü, Anıtkabir, Ağrı Dağı…) Wikimedia Commons'tan serbest lisansla toplandı ve elle elendi: 1.846 fotoğraftan 681'i kaldı.
Ders bitince aynı 30 istek ve tohumla önce-sonra çizimleri ve 100 yazılık harf sınavı kendiliğinden yapılır. Yeni sürüm ancak Halil onaylarsa yayına alınır.
