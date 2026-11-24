"""Fix the number of threads of the BLAS and OpenMP libraries.

The lbfgs fit of the logistic regression depends on the BLAS thread count:
with 8 instead of 20 threads the test probabilities differ by up to 0.0017.
The submission was produced with 20 threads (the machine's core count), so the
entry scripts pin that number on every machine.
"""

from threadpoolctl import threadpool_limits

N_THREADS = 20


def pin_threads(n_threads: int = N_THREADS) -> threadpool_limits:
    """Limit every loaded BLAS and OpenMP pool to `n_threads` for the rest of the process."""
    return threadpool_limits(limits=n_threads)
