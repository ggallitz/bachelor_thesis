#!/usr/bin/env bash
# Run once from repository root with network access. The batch commands never call setup.
set -euo pipefail
test -x .venv/bin/python || python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r pilot/requirements.lock
if [[ " $* " == *" --v6 "* ]]; then
 python -m pip install --no-deps --target .venv/paddle -r pilot/paddle.lock
 for pair in det:106c97591b235f607453300d9fc8c1cad1b25488 rec:bd619643acac4b9650c040234da8d944476ee3f1; do
  model=PP-OCRv6_small_${pair%:*}
  mkdir -p ".venv/$model"
  for file in inference.json inference.pdiparams inference.yml; do
   curl -fLSs --retry 3 "https://huggingface.co/PaddlePaddle/$model/resolve/${pair#*:}/$file" -o ".venv/$model/$file"
  done
 done
fi
if [[ " $* " == *" --qwen "* ]]; then
 (
 cd .venv
 mkdir -p qwen
 cd qwen
 for file in Qwen3VL-2B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf; do
  curl -fLSs --retry 3 -C - "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/$file" -o "$file"
 done
 curl -fLSs --retry 3 https://github.com/ggml-org/llama.cpp/releases/download/b13340/llama-b13340-bin-ubuntu-arm64.tar.gz -o llama.tar.gz
 sha256sum -c ../../pilot/qwen.sha256
 tar xzf llama.tar.gz
 )
fi
if [[ " $* " == *" --media "* ]]; then
 (
 mkdir -p .venv/media
 cd .venv/media
 curl -fsSL https://registry.npmjs.org/@ffmpeg-installer/linux-arm64/-/linux-arm64-4.1.4.tgz -o ffmpeg.tgz
 curl -fsSL https://registry.npmjs.org/@ffprobe-installer/linux-arm64/-/linux-arm64-5.2.0.tgz -o ffprobe.tgz
 for pkg in libgl1 libglvnd0 libglx0; do
  file=${pkg}_1.7.0-3_arm64.deb
  curl -fsSL "https://ports.ubuntu.com/ubuntu-ports/pool/main/libg/libglvnd/$file" -o "$file"
 done
 sha256sum -c ../../pilot/media.sha256
 for file in libgl{1,vnd0,x0}_1.7.0-3_arm64.deb; do dpkg-deb -x "$file" .; done
 for tool in ffmpeg ffprobe; do
  tar xzf "$tool.tgz" "package/$tool"
  install -m755 "package/$tool" "../bin/$tool"
 done
 )
fi
