"""Fix the number of threads of the BLAS and OpenMP libraries.

The lbfgs fit of the logistic regression depends on the BLAS thread count:
with 8 instead of 20 threads the test probabilities differ by up to 0.0017.
The selected submission was made with 20 threads (the machine's core count), so
run_submission.py pins that number on every machine, and so does pin_threads by
default. Sweeps that pass another count were run with it, and pinning it keeps
their scores reproducible.
"""

import os

from threadpoolctl import threadpool_limits

N_THREADS = 20


def pin_threads(n_threads: int = N_THREADS) -> threadpool_limits:
    """Use `n_threads` in every BLAS and OpenMP pool for the rest of the process.

    The limits apply to libraries that are already loaded. The environment
    variables cover libraries loaded later and child processes.
    """
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(n_threads)
    return threadpool_limits(limits=n_threads)
