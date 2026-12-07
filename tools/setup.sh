#!/usr/bin/env bash
# Environment setup: create <repo>/.venv and install a pinned stack from the
# internet (PyPI, download.pytorch.org, wheels.vllm.ai). Models are NOT downloaded here.
# <root> is the repository root.
#
# Usage: bash tools/setup.sh
#   STACK=cu129 (default) vLLM 0.32.0 + torch 2.13.0, CUDA 12.9 build. Runs on NVIDIA drivers of the
#                         CUDA 12.x family (e.g. a CUDA 12.8 / R570 driver) through CUDA minor-version
#                         compatibility. The original machine was re-measured with this same stack.
#   STACK=cu130           the stack of the original measurements: vLLM 0.34.0 + torch 2.14.0, CUDA
#                         13.0 build; needs an NVIDIA driver >= 580.
#   PYTHON=python3.12     interpreter used to create the virtual environment (3.12 recommended)
#   A PyPI mirror can be set the usual way (PIP_INDEX_URL=...); the PyTorch and vLLM wheel indexes
#   below can be overridden with TORCH_INDEX=... and VLLM_INDEX=...
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="$REPO"
PY="${PYTHON:-python3}"
STACK="${STACK:-cu129}"

"$PY" -c 'import sys; assert sys.version_info[:2] >= (3, 10), sys.version' \
  || { echo "ERROR: need Python >= 3.10 (3.12 recommended; the original runs used 3.12)"; exit 1; }
command -v nvidia-smi > /dev/null || { echo "ERROR: nvidia-smi not found; an NVIDIA GPU is required"; exit 1; }
command -v gcc > /dev/null || command -v cc > /dev/null \
  || { echo "ERROR: no C compiler (gcc). Triton, used by the default vLLM arm, compiles a small C file at run time."; exit 1; }
if grep -qi microsoft /proc/version 2> /dev/null; then
  echo "NOTE: this kernel reports Microsoft (WSL). The main results were measured on native Linux."
fi
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
echo "GPU driver: $DRIVER   stack: $STACK"
if [ "$STACK" = cu130 ] && [ "${DRIVER%%.*}" -lt 580 ] 2> /dev/null; then
  echo "ERROR: STACK=cu130 needs driver >= 580 (found $DRIVER). Use the default STACK=cu129."; exit 1
fi
if [ "${DRIVER%%.*}" -lt 525 ] 2> /dev/null; then
  echo "ERROR: driver $DRIVER is older than R525; CUDA 12.x builds cannot run on it."; exit 1
fi
if [ "$STACK" = cu129 ] && [ "${DRIVER%%.*}" -lt 575 ] 2> /dev/null; then
  echo "NOTE: driver $DRIVER is older than the CUDA 12.9 runtime of this stack; it runs through CUDA"
  echo "      minor-version compatibility. The vLLM generation test at the end of this script checks it."
fi

if [ ! -x "$ROOT/.venv/bin/python" ]; then
  "$PY" -m venv "$ROOT/.venv" || { echo "ERROR: could not create the virtual environment (python3-venv installed?)"; exit 1; }
fi
PIP="$ROOT/.venv/bin/pip"
"$PIP" install --upgrade pip > /dev/null
COMMON=("sentence-transformers==6.3.0" "numpy==2.3.5" scipy aiohttp)   # plotting libraries are not needed here
# A configured PyPI mirror may lag behind PyPI (e.g. without transformers 5.19); keep PyPI itself
# as a further source so pinned versions can always be found. Set PYPI_FALLBACK= (empty) to disable.
PYPI_FALLBACK="${PYPI_FALLBACK-https://pypi.org/simple}"
EXTRA=(); [ -n "$PYPI_FALLBACK" ] && EXTRA=(--extra-index-url "$PYPI_FALLBACK")
case "$STACK" in
  cu129)
    TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu129}"
    VLLM_INDEX="${VLLM_INDEX:-https://wheels.vllm.ai/0.32.0/cu129}"
    "$PIP" install "${EXTRA[@]}" --extra-index-url "$TORCH_INDEX" --extra-index-url "$VLLM_INDEX" \
      "vllm==0.32.0+cu129" "torch==2.13.0+cu129" "torchvision==0.28.0+cu129" "torchaudio==2.11.0+cu129" \
      "torchcodec==0.16.0+cu129" "transformers==5.19.0" "${COMMON[@]}" \
      || { echo "ERROR: package installation failed"; exit 1; } ;;
  cu130)
    "$PIP" install "${EXTRA[@]}" "vllm==0.34.0" "torch==2.14.0" "transformers==5.22.2" "${COMMON[@]}" \
      || { echo "ERROR: package installation failed"; exit 1; } ;;
  *) echo "ERROR: unknown STACK=$STACK (cu129 or cu130)"; exit 1 ;;
esac
echo "$STACK" > "$ROOT/.venv/STACK"
# No package of the CUDA-12 stack may link CUDA-13 libraries (a 12.8 driver cannot load them;
# vllm pulls torchcodec, whose PyPI build is CUDA 13 -- hence the explicit +cu129 pin above).
if [ "$STACK" = cu129 ]; then
  BAD=$(grep -rl --include='*.so*' -e 'libcudart.so.13' -e 'libnvrtc.so.13' \
        "$ROOT"/.venv/lib/python3*/site-packages/{torch,torchvision,torchaudio,torchcodec,vllm} 2> /dev/null | head -3)
  [ -z "$BAD" ] || { echo "ERROR: CUDA-13 libraries found in the CUDA-12 stack:"; echo "$BAD"; exit 1; }
fi

"$ROOT/.venv/bin/python" - << 'EOF' || { echo "ERROR: environment check failed"; exit 1; }
import torch, transformers, vllm
assert torch.cuda.is_available(), "CUDA is not available to PyTorch (driver too old for this stack?)"
x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
torch.cuda.synchronize(); (x @ x).sum().item()          # one real kernel on the GPU
free, total = torch.cuda.mem_get_info()
print(f"SETUP_OK torch {torch.__version__} (CUDA {torch.version.cuda}) | vllm {vllm.__version__} "
      f"| transformers {transformers.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}, {total / 2**30:.1f} GiB total, {free / 2**30:.1f} GiB free")
if total < 15 * 2**30:
    print("WARNING: less than 16 GiB of GPU memory; the largest profile cells may be skipped or fail")
EOF

# A real generation on both vLLM arms (eager; compiled + CUDA graphs), without network access.
# Needs the model files (paraqa_models.tar); skipped with a note if they are not unpacked yet.
cd "$REPO" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
  timeout 900 "$ROOT/.venv/bin/python" tools/vllm_smoke.py \
  || { echo "ERROR: vLLM generation test failed (see the messages above)"; exit 1; }
echo "SETUP_DONE"
