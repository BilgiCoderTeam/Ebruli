#!/bin/bash
# T4'lü kutuda istem modeli işleri. Kutu uyuyup uyanabilir: aynı komutu yeniden vermek yeterli, iş kaldığı yerden sürer;
# çalışan işe dokunulmaz. Birden çok kartlı makinede GPU=1 bash scripts/t4.sh ... ile kart seçilir.
#   bash scripts/t4.sh kur                  ortam, llama-server ve Kıvılcım
#   bash scripts/t4.sh cift 0/2             eğitim çiftleri: listenin 2 parçasından 0. parça
#   bash scripts/t4.sh olc                  Bilge: bellek ve hız (~20 adım)
#   bash scripts/t4.sh egit a --lr 1e-4     Bilge LoRA'sı; ayarlar outputs/istem-a altında
#   bash scripts/t4.sh sinav a              50 istemlik sınav (a yerine taban: eğitilmemiş model)
#   bash scripts/t4.sh durum
set -eu
cd "$(dirname "$0")/.."
G=${GPU:-0} PORT=$((18290 + ${GPU:-0})) PAIRS=${PAIRS:-data/istem_ciftleri.jsonl}
export CUDA_VISIBLE_DEVICES=$G PATH="$HOME/.local/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_XET_HIGH_PERFORMANCE=1
LLAMA=b13718 GGUF_REV=21a69a59855d967dc92580abfdb4516a1f202cc3 GGUF=Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf
mkdir -p log data
# Kapalı depo: anahtarı kutuya koymadan indirilmiş klasör varsa o kullanılır
yerel=(); [ -f data/bilge/model.safetensors ] && yerel=(--model data/bilge)

is() { # is <ad> komut...: arka planda, aynı addan tek kopya
  local ad=$1; shift
  if flock -n "log/$ad.kilit" true; then setsid nohup flock -n "log/$ad.kilit" "$@" >>"log/$ad.log" 2>&1 </dev/null & sleep 1; echo "$ad başladı"
  else echo "$ad sürüyor: $(tail -n 1 "log/$ad.log" | cut -c1-200)"; fi
}

case "${1:-durum}" in
  kur)
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
    uv pip install -q -p .venv/bin/python -e '.[istem]'
    .venv/bin/python -c 'import torch; x = torch.randn(64, 64, device="cuda", dtype=torch.float16); print(torch.__version__, torch.cuda.get_device_name(), float((x @ x).float().norm()) > 0)'
    u=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA
    [ -x llama/llama-server ] || { mkdir -p llama; for f in llama cudart-llama; do curl -fsSL "$u/$f-$LLAMA-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz -C llama --strip-components=1; done; }
    [ -f "data/$GGUF" ] || { curl -fL -C - --retry 5 -sS -o "data/$GGUF.part" "https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF/resolve/$GGUF_REV/$GGUF"; mv "data/$GGUF.part" "data/$GGUF"; }
    echo "kurulum tamam" ;;
  cift)
    i=${2:-0/1}; out=data/cift-${i/\//-}.jsonl
    if ! curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null; then
      is "llama$G" bash scripts/t4.sh sunucu
      for _ in $(seq 60); do curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 2; done
    fi
    is "cift${i/\//-}" .venv/bin/python -m ebruli.prompt.pairs --captions data/itu_long.jsonl --out "$out" --reverse --part "$i" --workers 8 --url "http://127.0.0.1:$PORT" --gateway ""
    wc -l "$out" 2>/dev/null || true ;;
  sunucu) # Kıvılcım; `cift` kendisi başlatır
    o=(-m "data/$GGUF" --host 127.0.0.1 --port "$PORT" -ngl 99 -fa on -c 16384 --parallel 8 --cache-ram 0 --jinja) # kutuda 8 GB bellek var: varsayılan istem önbelleği (8 GB) süreci öldürüyor
    LD_LIBRARY_PATH=$PWD/llama llama/llama-server --version >/dev/null 2>&1 && exec env LD_LIBRARY_PATH="$PWD/llama" llama/llama-server "${o[@]}"
    # Ubuntu 22.04: hazır derleme glibc 2.38 ister. 24.04 kabında, makinenin kendi sürücü kitaplıklarıyla çalışır
    L=/usr/lib/x86_64-linux-gnu v=()
    for f in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 $(cd $L && ls libnvidia-gpucomp.so.*) libgomp.so.1; do v+=(-v "$L/$f:/surucu/$f:ro"); done
    docker rm -f "llama$G" >/dev/null 2>&1 || true
    exec docker run --rm --name "llama$G" --network host --device "/dev/nvidia$G" --device /dev/nvidiactl --device /dev/nvidia-uvm "${v[@]}" \
      -v "$PWD/llama:/is/llama:ro" -v "$PWD/data:/is/data:ro" -w /is -e LD_LIBRARY_PATH=/is/llama:/surucu ubuntu:24.04 llama/llama-server "${o[@]}" ;;
  olc) .venv/bin/python -m ebruli.prompt.train --pairs "$PAIRS" --out outputs/olcum --probe "${yerel[@]}" ;;
  egit) ad=$2; shift 2; is "egit-$ad" .venv/bin/python -m ebruli.prompt.train --pairs "$PAIRS" --out "outputs/istem-$ad" "${yerel[@]}" "$@" ;;
  sinav) # ad taban ise LoRA'sız
    l=(--lora "outputs/istem-$2/best"); [ "$2" = taban ] && l=()
    is "sinav-$2" .venv/bin/python -m ebruli.prompt.expand "${l[@]}" "${yerel[@]}" --file configs/istem_50.txt --report "outputs/sinav-$2.md" ;;
  durum) nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader; uptime; tail -n 2 log/*.log 2>/dev/null; wc -l data/cift-*.jsonl 2>/dev/null || true ;;
  *) sed -n 2,10p "$0"; exit 1 ;;
esac
