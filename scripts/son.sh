#!/bin/bash
# Son eğitim, baştan sona: 768 px, sonra 1024 px. Her adım bitince işaret bırakır; yeniden başlatılınca kaldığı yerden sürer.
# Kullanım (sunucuda): tmux new -d -s son "scripts/son.sh"
set -uo pipefail; cd "$(dirname "$0")/.."; . .venv/bin/activate
export PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=outputs/son.log; yaz() { echo "$(date -u '+%F %T') $*" | tee -a $L; }
yaz "BASLADI, boş disk $(df -h --output=avail / | tail -1)"
if [ ! -d outputs/son-768/last ]; then
  scripts/egitim.sh configs/son_768.yaml || { yaz "768 DURDU"; exit 1; }
fi
if [ ! -d outputs/son-768b/last ]; then
  scripts/egitim.sh configs/son_768b.yaml || { yaz "768b DURDU"; exit 1; }
fi
yaz "768 BITTI"; rm -rf data/latents/768 outputs/son-768*/step-*   # 1024 latentlerine yer aç
if [ ! -d outputs/son-1024/last ]; then
  # Ara sonuç görselleri: latentler hazırlanırken üretilir, eğitim onları bekler (ikisi birlikte belleğe sığmaz)
  python -W ignore scripts/ara_ornek.py outputs/son-768b/last outputs/ara-son > outputs/ara-son.log 2>&1 & ORNEK=$!
  # Başka makinede bekleyen 1024 latentleri ve son tarif dosyaları gelsin; 30 dakikada gelmezse burada hazırlanır
  for i in $(seq 180); do [ -f outputs/1024-hazir ] && break; sleep 10; done; yaz "1024 dosyaları: $(ls outputs/1024-hazir 2>/dev/null || echo gelmedi)"
  # 768 sürerken gelen sahneler bu kısma katılır: 768 px eğitiminin verisi yarıda değişmesin diye bekletildi
  ebruli -c configs/son_1024.yaml collect yazi_sahne -n 20000 >> $L 2>&1
  ebruli -c configs/son_1024.yaml latents >> $L 2>&1; wait $ORNEK; yaz "ara görseller: $(ls outputs/ara-son/*.webp 2>/dev/null | wc -l)/36"
  scripts/egitim.sh configs/son_1024.yaml || { yaz "1024 DURDU"; exit 1; }
fi
yaz "1024 BITTI"
