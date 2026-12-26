# AGENTS.md

Ebruli: Z-Image (6B) üzerine Türkçe text-to-image ince ayarı. Önce PLAN.md, sonra DEVLOG.md'nin son kaydını oku.

## Kurallar

- Yazışma, belge ve yorumlar Türkçe. Kod kısa ve düz; yeni bağımlılık eklemeden önce gerekçesini PLAN.md'ye yaz.
- **Uydurma yok.** Ölçmediğin hızı, belleği, kaliteyi yazma. Veri seti lisansını kartından doğrula, emin değilsen `commercial=False`.
- Anahtar, token, parola, `.env` ve gizli SSH anahtarı commit edilmez. Veri, ağırlık ve çıktı da git'e girmez.
- Ölçüm setleri (`dotting-test`, `xm3600`, `flickr8k-turkish`) eğitime **giremez**.
- `flow.py`'yi değiştirirsen `tests/test_train.py` geçmeli: işaret ya da zaman yönü yanlışsa model sessizce bozulur.
- Her anlamlı iş sonunda DEVLOG.md'nin **üstüne** tarihli kayıt ekle: ne yapıldı, ne ölçüldü, ne denenmedi.

- Her adımı ayrı commit'le kaydet ve hemen gönder: ekip çalışmayı repodan izliyor.
- Kod için `main`'e doğrudan yazma (DEVLOG ve PLAN kayıtları hariç): dal aç, PR aç, onay bekle (README, Katkı). Sunucudaki `~/Ebruli` kodunu elle değiştirme, sonraki yayında silinir.

## Komutlar

```bash
ruff check . && pytest -q       # her commit'ten önce
scripts/egitim.sh <ayar.yaml>   # hazırlık + eğitim, tmux içinde
scripts/smoke.sh                # GPU'da uçtan uca küçük deneme
python scripts/bench.py         # hız ve bellek
```

## Yapı

| Yol | Görev |
|---|---|
| `src/ebruli/config.py` | YAML ayarları; bilinmeyen anahtar hata verir |
| `src/ebruli/data/sources.py` | Veri kaynakları. Yeni kaynak: `Raw` üreten fonksiyon + `SOURCES` + PLAN.md satırı |
| `src/ebruli/data/collect.py` | İndirme, süzme, kopya ayıklama, manifest |
| `src/ebruli/data/latents.py` | VAE önbelleği |
| `src/ebruli/data/dataset.py` | Açıklama çeşitlemesi, ağırlıklı ve kovalı örnekleme |
| `src/ebruli/flow.py` | Akış eşleştirme kaybı |
| `src/ebruli/train.py` | LoRA eğitimi, doğrulama, EMA, kaldığı yerden sürme |
| `src/ebruli/sample.py` | Görsel üretme, taban modelle karşılaştırma |

## Sunucu

Giriş: [docs/sunucu.md](docs/sunucu.md). GPU ortak kullanılabilir: başlamadan `nvidia-smi`'ye bak, uzun işi `tmux` içinde çalıştır.
Başkasının sürecini durdurma. `df -h /` 10 GB'ın altındaysa veri toplama.
