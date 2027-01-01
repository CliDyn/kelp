"""Numba's names as KELP uses them, with stand-ins in plain Python where Numba cannot be imported."""

try:
    from numba import get_num_threads, get_thread_id, njit, prange
    HAS_NUMBA = True
# Not only ImportError: versions of NumPy and Numba that do not fit raise
# other errors at the import, and KELP then runs without the compiled path.
except Exception:  # pragma: no cover - only without numba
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
