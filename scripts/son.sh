#!/bin/bash
# Son eğitim, baştan sona. Her adım bitince işaret bırakır; yeniden başlatılınca kaldığı yerden sürer.
#   1. son_768 + son_768b: harfler (768 px)      2. foto_768: doğal görünüm, yalnız gerçek fotoğraf
#   3. son_1024: 2'nin görünümü taban modele eritilir, 1'in harfleri onun üstünde 1024 px'te sürer
# Kullanım (sunucuda): tmux new -d -s son "scripts/son.sh"
set -uo pipefail; cd "$(dirname "$0")/.."; . .venv/bin/activate
export PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=outputs/son.log; yaz() { echo "$(date -u '+%F %T') $*" | tee -a $L; }
yaz "BASLADI, boş disk $(df -h --output=avail / | tail -1)"
for k in son-768 son-768b foto-768; do
  [ -d outputs/$k/last ] || scripts/egitim.sh configs/${k/-/_}.yaml || { yaz "$k DURDU"; exit 1; }
done
yaz "768 BITTI"; rm -rf data/latents/768 outputs/*-768*/step-*   # 1024 latentlerine yer aç
if [ ! -d outputs/son-1024/last ]; then
  python -W ignore scripts/ciz.py configs/bakis_foto.json outputs/bakis-foto > outputs/bakis-foto.log 2>&1 & CIZ=$!   # gözle bakılacak görseller
  ebruli -c configs/son_1024.yaml collect yazi_sahne -n 20000 >> $L 2>&1
  ebruli -c configs/son_1024.yaml latents >> $L 2>&1; wait $CIZ; yaz "latent: $(find data/latents/1024 -name '*.safetensors' | wc -l), bakış görseli: $(ls outputs/bakis-foto/*.webp | wc -l)"
  scripts/egitim.sh configs/son_1024.yaml || { yaz "1024 DURDU"; exit 1; }
fi
yaz "1024 BITTI"
