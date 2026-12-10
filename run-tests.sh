#!/bin/sh
# Run the test suite in parallel. Extra arguments go to pytest, e.g.
#   ./run-tests.sh -m "not slow"                 # quick run
#   ./run-tests.sh tests/monitor                 # one area
#   ./run-tests.sh -n 0 tests/monitor/test_stl.py   # serially

cd "$(dirname "$0")"
# One thread per worker: with pytest-xdist running one worker per core,
# letting torch/TF/BLAS spawn their own thread pools oversubscribes the CPU.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
pytest -n auto "$@"
