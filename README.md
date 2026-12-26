# Ebruli

Türkçe istemlerden görsel üreten bir model. [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (6B, Apache 2.0) üzerine ince ayar.

Hedef: Türkçeyi doğrudan anlayan, Türkiye'ye özgü konuları bilen ve görselin içine `ı ğ ş İ` harflerini doğru yazan bir model.

## Şu an neredeyiz

**2. aşama eğitim sürüyor** (1024 px); 1. aşama 26 Aralık 2026'da bitti. Model henüz yayınlanmadı. Son durum her zaman [DEVLOG.md](DEVLOG.md)'nin en üstünde, sıradaki işler ve alınan kararlar
[PLAN.md](PLAN.md)'de. Yeni katılan önce bu ikisini okusun.

**Yapacak iş arıyorsan:** [docs/gorevler.md](docs/gorevler.md)

## Kurulum

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -U uv && uv pip install -e ".[data,train,dev]"
pytest -q
```

Yazı görselleri için Türkçe harfleri tam `.ttf` dosyaları gerekir: `/usr/share/fonts`, `~/.fonts` ya da `data/fonts`.

## Kullanım

```bash
ebruli collect pd12m_tr -n 40000   # kaynaklar: pd12m_tr itu_long itu_short commons text_tr yazi_sahne
ebruli report                      # ne toplandı, ne kadarı ticari kullanıma açık
ebruli latents                     # görselleri bir kez VAE'den geçir
ebruli train                       # 768 px; yarıda kalırsa aynı komut kaldığı yerden sürer
ebruli -c configs/lora_1024.yaml latents && ebruli -c configs/lora_1024.yaml train   # 1024 px devam
ebruli sample --lora outputs/lora-768/best --compare   # solda taban model, sağda Ebruli
```

Önce uçtan uca küçük deneme: `scripts/smoke.sh`. Ayarlar `configs/` içindedir; ikisi de tek 48 GB GPU (L40S) için ölçülerek seçildi.

## Katkı

1. Dal açın, değişikliği yapın, PR açın. Denetim kendiliğinden çalışır.
2. Ekipten **başka biri** *Files changed → Review changes → Approve* der.
3. Denetim yeşilse PR kendiliğinden `main`'e girer. Onaydan sonra commit atılırsa yeniden onay gerekir.
4. `main` birkaç dakika içinde GPU sunucusuna geçer (`~/Ebruli/SURUM`). O sırada eğitim ya da başka bir `ebruli` işi sürüyorsa bitmesini bekler.

Eğitim hiçbir zaman kendiliğinden başlamaz. Kod için `main`'e doğrudan commit atmayın; yalnız DEVLOG/PLAN kayıtları doğrudan girebilir.

## Belgeler

- [PLAN.md](PLAN.md): veri setleri, eğitim planı, ölçütler
- [DEVLOG.md](DEVLOG.md): ne yapıldı, ne ölçüldü
- [AGENTS.md](AGENTS.md): yapay zekâ ajanları ve geliştiriciler için kurallar
- [docs/gorevler.md](docs/gorevler.md): açık görevler, kim ne yapıyor
- [docs/sunucu.md](docs/sunucu.md): GPU sunucusuna giriş
