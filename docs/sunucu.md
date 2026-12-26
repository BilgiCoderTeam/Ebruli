# GPU sunucusuna giriş

| | |
|---|---|
| Adres | `halil@3.125.49.49` (port 22) |
| Makine | AWS g6e.xlarge: 4 çekirdek, 30 GB bellek, 96 GB disk |
| GPU | NVIDIA L40S, 48 GB (kullanılabilir 46 068 MiB) |
| Sistem | Ubuntu 24.04, Python 3.12; `halil` yönetici değil |
| Proje | `~/Ebruli`, sanal ortam `~/Ebruli/.venv` |

## Bağlanma

Sunucu yalnız **izin verilen IP'lerden** bağlantı kabul eder. Şu an izinli olan: `66.245.213.20` (halley VDS).

```bash
# halley üzerinde
ssh -i /root/.ssh/halil_ed25519 -o IdentitiesOnly=yes halil@3.125.49.49
```

Kısa yol için `~/.ssh/config`:

```
Host ebruli
  HostName 3.125.49.49
  User halil
  IdentityFile /root/.ssh/halil_ed25519
  IdentitiesOnly yes
  ConnectTimeout 20
```

Sonra `ssh ebruli`. Bağlantı ara sıra ilk denemede zaman aşımına uğruyor; ikinci deneme genelde yeterli.

**Gizli anahtar bu depoda yoktur ve hiçbir zaman eklenmez.** Başka biri girecekse:

1. Kendi anahtarını üretir: `ssh-keygen -t ed25519`
2. `.pub` dosyasını ve IP adresini (`curl -4 checkip.amazonaws.com`) sunucu yöneticisine verir
3. Yönetici Security Group'a IP'yi, `authorized_keys`'e anahtarı ekler

## Kod gönderme ve uzun işler

`main` sunucuya kendiliğinden geçer (halley'deki `ebruli-yayin.timer`); elle kod göndermeyin.

```bash
ssh ebruli
cat Ebruli/SURUM            # sunucudaki sürüm
cd Ebruli && . .venv/bin/activate
tmux new -s egitim          # bağlantı kopsa da eğitim sürer; çıkış: Ctrl+B, D
ebruli train
tmux attach -t egitim       # geri dön
tail -f outputs/lora-768/log.jsonl
```

Sunucu yeniden başlatılırsa IP değişebilir; makine kapalıyken ücret işlemesin diye uzun aralarda yöneticiye haber verin.
