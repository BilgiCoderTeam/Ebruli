#!/bin/bash
# Latent hazırlığı + eğitim. Düşerse son kayıttan en çok 3 kez sürdürür.
# Kullanım (sunucuda): tmux new -d -s egitim "scripts/egitim.sh configs/lora_768.yaml"
set -uo pipefail; cd "$(dirname "$0")/.."; . .venv/bin/activate
C=${1:?ayar dosyası gerekli, ör. configs/lora_768.yaml}
O=$(python -c "import sys; from ebruli.config import load; print(load(sys.argv[1]).train.output)" "$C") || exit 1
mkdir -p "$O"; L=$O/konsol.log; saat() { date -u '+%F %T'; }
echo "BASLADI $(saat)" >> "$L"
ebruli -c "$C" latents >> "$L" 2>&1 || { echo "LATENT HATASI $(saat)" >> "$L"; exit 1; }
for i in 1 2 3; do
  ebruli -c "$C" train >> "$L" 2>&1 && { echo "BITTI $(saat)" >> "$L"; exit 0; }
  echo "DUSTU $i $(saat)" >> "$L"; sleep 20
done
echo "DURDU: 3 kez düştü $(saat)" >> "$L"; exit 1
