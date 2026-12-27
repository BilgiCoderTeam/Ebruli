#!/bin/bash
# Latent hazırlığı + eğitim. Düşerse son kayıttan sürdürür; ilerlemeden 3 kez düşerse durur.
# Kullanım (sunucuda): tmux new -d -s egitim "scripts/egitim.sh configs/lora_768.yaml"
set -uo pipefail; cd "$(dirname "$0")/.."; . .venv/bin/activate
C=${1:?ayar dosyası gerekli, ör. configs/lora_768.yaml}
O=$(python -c "import sys; from ebruli.config import load; print(load(sys.argv[1]).train.output)" "$C") || exit 1
mkdir -p "$O"; L=$O/konsol.log; saat() { date -u '+%F %T'; }
echo "BASLADI $(saat)" >> "$L"
ebruli -c "$C" latents >> "$L" 2>&1 || { echo "LATENT HATASI $(saat)" >> "$L"; exit 1; }
kayit() { ls -d "$O"/step-* 2>/dev/null | sort -V | tail -1; }
n=0; once=$(kayit)
while [ $n -lt 3 ]; do
  ebruli -c "$C" train >> "$L" 2>&1 && { echo "BITTI $(saat)" >> "$L"; exit 0; }
  yeni=$(kayit); if [ "$yeni" != "$once" ]; then n=1; else n=$((n + 1)); fi; once=$yeni   # arada yeni kayıt varsa ilerliyor demektir, sayaç baştan
  echo "DUSTU $n, son kayıt ${once:-yok} $(saat)" >> "$L"; sleep 20
done
echo "DURDU: ilerlemeden 3 kez düştü $(saat)" >> "$L"; exit 1
