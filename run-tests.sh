#!/bin/sh

export PYTHONPATH=`pwd`
# One thread per worker: with pytest-xdist running one worker per core,
# letting torch/TF/BLAS spawn their own thread pools oversubscribes the CPU.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
cd tests
pytest -n auto "$@"
