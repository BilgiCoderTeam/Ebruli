# Ebruli

Türkçe istemlerden görsel üreten bir model. [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (6B, Apache 2.0) üzerine ince ayar.

Hedef: Türkçeyi doğrudan anlayan, Türkiye'ye özgü konuları bilen ve görselin içine `ı ğ ş İ` harflerini doğru yazan bir model.

## Kurulum

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -U uv && uv pip install -e ".[data,train,dev]"
pytest -q
```

Yazı görselleri için Türkçe harfleri tam `.ttf` dosyaları gerekir: `/usr/share/fonts`, `~/.fonts` ya da `data/fonts`.

## Kullanım

```bash
ebruli collect pd12m_tr -n 40000   # kaynaklar: pd12m_tr itu_long itu_short commons text_tr
ebruli report                      # ne toplandı, ne kadarı ticari kullanıma açık
ebruli latents                     # görselleri bir kez VAE'den geçir
ebruli train                       # 768 px; yarıda kalırsa aynı komut kaldığı yerden sürer
ebruli -c configs/lora_1024.yaml latents && ebruli -c configs/lora_1024.yaml train   # 1024 px devam
ebruli sample --lora outputs/lora-768/best --compare   # solda taban model, sağda Ebruli
```

Önce uçtan uca küçük deneme: `scripts/smoke.sh`. Ayarlar `configs/` içindedir; ikisi de tek 48 GB GPU (L40S) için ölçülerek seçildi.

## Belgeler

- [PLAN.md](PLAN.md): veri setleri, eğitim planı, ölçütler
- [DEVLOG.md](DEVLOG.md): ne yapıldı, ne ölçüldü
- [AGENTS.md](AGENTS.md): yapay zekâ ajanları ve geliştiriciler için kurallar
- [docs/sunucu.md](docs/sunucu.md): GPU sunucusuna giriş
