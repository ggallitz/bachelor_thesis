source .venv/bin/activate
export PYTHONPATH="$PWD/.venv/paddle${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PWD/.venv/media/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
