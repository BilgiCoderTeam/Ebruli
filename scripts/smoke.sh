#!/bin/bash
# Uçtan uca küçük deneme: veri → latent → 30 adım eğitim → görsel. Kod ve bellek denetimi içindir, kalite için değil.
set -euo pipefail; cd "$(dirname "$0")/.."
E="ebruli -c configs/smoke.yaml"
$E collect text_tr -n 60; $E collect commons -n 60; $E collect pd12m_tr -n 120
$E report; $E latents; $E train
$E sample --lora outputs/smoke/last --compare --steps 20 --out outputs/smoke/samples
