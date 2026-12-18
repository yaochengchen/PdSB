#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MAX_JOBS=2 TORCH_EXTENSIONS_DIR="$PWD/torch_build"
export PDSB_DENSE_MAX=4096
unset PDSB_ARCH TORCH_CUDA_ARCH_LIST
mode=${1:-smoke}
case "$mode" in
  smoke|full|report|joint|validate|im) ;;
  *) echo 'bash launch.sh smoke|full|report|joint|validate|im'; exit 2 ;;
esac
if [[ "$mode" == report ]]; then python -B -u report.py; exit; fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one allocated, idle GPU first.' >&2
    exit 2
fi
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then echo 'Use one GPU for the timing comparison.'; exit 2; fi
command -v nvcc
command -v ninja
python -B -c "import sys,torch,numpy,scipy.sparse; print(sys.executable, torch.__version__, torch.version.cuda, numpy.__version__);assert sys.version_info >= (3,10) and torch.cuda.is_available()"
case "$mode" in
 smoke) python -B -u campaign.py smoke ;;
 full)
    python -B -u campaign.py smoke
    python -B -u campaign.py full
    python -B -u report.py
    echo RETURN_READY
    ;;
 *) python -B -u campaign.py full --part "$mode" ;;
esac

