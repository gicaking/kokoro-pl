#!/usr/bin/env bash
# Godzinna proba treningu Kokoro PL na karcie NVIDIA (Linux albo WSL2). Dwa kroki:
#   bash test_gpu.sh przygotuj    instalacja (okolo 4 GB pobierania), karty NIE dotyka, ComfyUI moze dzialac
#   bash test_gpu.sh              pomiar, potrzebuje wolnej karty; konczy sie sam po 60 min
# Wynik: raport.txt (to odeslac) i test.log. Bez sudo, wszystko w tym katalogu; sprzatanie = skasowac katalog.
# Potrzeba: git, gcc, python3 z venv, okolo 15 GB dysku. Pobiera z: pytorch.org, pypi.org, github.com, huggingface.co.
set -uo pipefail
cd "$(dirname "$0")"; KROK=${1:-pomiar}
exec > >(tee -a test.log) 2>&1
echo "=== $KROK $(date '+%F %T')"
blad() { echo "STOP: $*"; echo "WERDYKT: NIE RUSZYLO, $*" > raport.txt; exit 1; }
command -v nvidia-smi >/dev/null || blad "brak nvidia-smi (sterownik NVIDIA)"
command -v git >/dev/null || blad "brak git"; command -v gcc >/dev/null || blad "brak gcc (monotonic_align)"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
free -g | head -2; df -h . | tail -1; nproc
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[ "$(df -BG --output=avail . | tail -1 | tr -dc 0-9)" -ge "${MIN_DYSK_GB:-15}" ] || blad "za malo dysku (potrzeba 15 GB)"
PY=${PY:-}
if [ -z "$PY" ]; then for p in python3.12 python3.11 python3.10; do command -v $p >/dev/null && { PY=$p; break; }; done; fi
if [ ! -x venv/bin/python ]; then
  if [ -n "$PY" ]; then $PY -m venv venv || blad "nie udalo sie zrobic venv (python3-venv?)"
  else   # nowe systemy (Ubuntu 26.04) maja tylko nowszego pythona: 3.12 pobieramy przez uv do tego katalogu
    echo "brak pythona 3.10 do 3.12, pobieram 3.12 przez uv do ./narzedzia"
    python3 -m venv narzedzia/uv && narzedzia/uv/bin/pip install -q uv || blad "nie udalo sie zainstalowac uv (python3-venv?)"
    UV_PYTHON_INSTALL_DIR=$PWD/narzedzia/python UV_CACHE_DIR=$PWD/narzedzia/cache UV_PYTHON_PREFERENCE=only-managed \
      narzedzia/uv/bin/uv venv -q --seed --python 3.12 venv || blad "uv nie pobral pythona 3.12"
  fi
fi
PY=$PWD/venv/bin/python; export PATH=$PWD/venv/bin:$PATH PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=$PWD/praca/hf
# RTX 50xx (Blackwell) wymaga kol z CUDA 12.8; torch 2.6 z Kaggle/Modal na niej nie ruszy
$PY -m pip install -q "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128 || blad "instalacja torcha"
printf 'torch==2.8.0\ntorchaudio==2.8.0\naccelerate>=1.0\ntransformers>=4.40,<5\nlibrosa>=0.10\n' > constraints.txt
export PIP_CONSTRAINT=$PWD/constraints.txt
$PY -m pip install -q tensorboard pandas scipy setuptools wheel || blad "instalacja bibliotek"
[ "$KROK" = przygotuj ] && { $PY test_gpu.py przygotuj && touch praca/gotowe && echo "PRZYGOTOWANE. Teraz: zwolnic karte i bash test_gpu.sh"; exit $?; }
[ -f praca/gotowe ] || { $PY test_gpu.py przygotuj && touch praca/gotowe || blad "przygotowanie"; }
export T0=$(date +%s)      # godzina liczy sie od teraz, bez instalacji
wolne=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$wolne" -ge "${MIN_VRAM_MB:-20000}" ] || blad "karta zajeta (wolne ${wolne} MB), zatrzymaj ComfyUI na czas proby"
$PY - <<'PYEOF' || blad "torch nie liczy na tej karcie"
import torch, time
p = torch.cuda.get_device_properties(0); print("torch", torch.__version__, "|", p.name, f"{p.total_memory/2**30:.0f} GB | cuda", torch.version.cuda)
x = torch.randn(4096, 4096, device="cuda"); x @ x; torch.cuda.synchronize(); t = time.time(); [x @ x for _ in range(20)]; torch.cuda.synchronize()
print(f"matmul 4096^2 x20: {time.time()-t:.2f} s")
PYEOF
$PY test_gpu.py pomiar
