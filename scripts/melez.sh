#!/bin/bash
# Magibu Melez'i L40S'te açar (vLLM), işi yapar, kapatır. Eğitim çalışırken KULLANILMAZ: ikisi birlikte sığmaz.
#   scripts/melez.sh kur            ortam bellekte (/dev/shm, ~9 GB): disk dar. Sunucu yeniden başlarsa yeniden kurulur
#   scripts/melez.sh ac             ağırlık ~/melez'de olmalı (22 GB); 127.0.0.1:8000'de açılır
#   scripts/melez.sh aciklama       kültür görsellerine açıklama → data/captions.jsonl
#   scripts/melez.sh kapat          sunucuyu durdurur
#   scripts/melez.sh sil            ağırlığı ve ortamı siler
set -euo pipefail; cd "$(dirname "$0")/.."
E=/dev/shm/vllm M=$HOME/melez PY=.venv/bin/python
case "${1:-}" in
  kur)
    export UV_CACHE_DIR=/dev/shm/uvc; U=.venv/bin/uv
    $U venv -q --python 3.12 $E; $U pip install -q -p $E/bin/python vllm==0.35.0; $U pip install -q -p $E/bin/python --no-deps "$M/vllm_eklentisi"; rm -rf /dev/shm/uvc ;;
  ac)
    # Konuşma uzunluğu kısa: bellek aynı anda çok görsele kalsın
    tmux new -d -s melez "cd /dev/shm && MODEL=$M ADRES=127.0.0.1 PORT=8000 BAGLAM=4096 HF_HUB_OFFLINE=1 PATH=$E/bin:\$PATH bash $M/vllm_eklentisi/baslat.sh --trust-request-mm-kwargs > $M/sunucu.log 2>&1"
    for _ in $(seq 200); do curl -sf -m 3 http://127.0.0.1:8000/health >/dev/null && { echo hazır; exit 0; }; sleep 3; done; tail -20 "$M/sunucu.log"; exit 1 ;;
  aciklama) for s in ebru commons_ara commons; do $PY -m ebruli.data.caption --source $s --out data/captions.jsonl ; done ;;
  kapat) tmux kill-session -t melez 2>/dev/null || true; for _ in $(seq 30); do pgrep -u "$USER" -f 'vllm serve' >/dev/null || break; sleep 1; done; nvidia-smi --query-gpu=memory.used --format=csv,noheader ;;
  sil) rm -rf "$M" "$E" ;;
  *) sed -n 2,8p "$0"; exit 1 ;;
esac
