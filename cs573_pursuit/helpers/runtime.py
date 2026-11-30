"""Shared CPU limits for independent simulation and encoding processes."""
import os


def limit_threads():
    """Avoid nested BLAS/OpenMP pools competing across worker processes."""
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '1'
