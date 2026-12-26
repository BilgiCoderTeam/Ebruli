# Geliştirme günlüğü

En yeni kayıt en üstte. Ölçülmeyen şey yazılmaz.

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
