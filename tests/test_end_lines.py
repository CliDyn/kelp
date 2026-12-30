"""The lines at the end of a run that say where the particles are (``tracking._end_lines``)."""
import numpy as np

from kelp.core.particles import make_state
from kelp.tracking import _end_lines


def test_alive_particles_without_a_position_are_named():
    """Such a particle moves no further in depth and is counted as alive: the reader of the output has to know.

    Mutants: dead particles counted; only ``z`` looked at."""
    st = make_state(np.array([1.0, 2.0, np.nan, 4.0, 5.0]), np.zeros(5), np.array([1.0, np.nan, 3.0, np.nan, 5.0]))
    st.status[3] = 3
    lines = _end_lines(st, 5, 5, coast=False)
    assert [x for x in lines if "no position" in x] == [
        "    alive: 2 have no position or no depth (NaN), which is an error of the run: do not use them, and report it"]
    st.lon[2], st.z[1] = 3.0, 2.0
    assert len(_end_lines(st, 5, 5, coast=False)) == 1
