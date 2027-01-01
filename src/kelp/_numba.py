"""Numba's names as KELP uses them, with stand-ins in plain Python where Numba is not installed."""

try:
    from numba import get_num_threads, get_thread_id, njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover - only without numba
    HAS_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        """``@njit`` and ``@njit(...)``: the function as it is."""
        if args and callable(args[0]):
            return args[0]
        return lambda func: func

    def get_num_threads() -> int:
        return 1

    def get_thread_id() -> int:
        return 0
