"""The two ways to run a part of the suite: ``KELP_TEST_CASES`` and ``KELP_TEST_SHARD`` (tests/conftest.py)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_spec = importlib.util.spec_from_file_location("kelp_tests_conftest", Path(__file__).with_name("conftest.py"))
_conftest = importlib.util.module_from_spec(_spec)

IDS = ["a.py::t[x]", "a.py::t[y]", "a.py::t[z]", "a.py::u", "b.py::t[x]", "b.py::C::t[x-1]", "b.py::C::t[x-[2]]"]


@pytest.fixture
def select(monkeypatch):
    for name in ("KELP_TEST_CASES", "KELP_TEST_SHARD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NUMBA_CACHE_DIR", "unused")   # loading the file sets it in a worker process
    _spec.loader.exec_module(_conftest)

    def run(**env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        dropped = []
        config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: dropped.extend(items)))
        items = [SimpleNamespace(nodeid=i) for i in IDS]
        _conftest.pytest_collection_modifyitems(config, items)
        kept = [i.nodeid for i in items]
        assert sorted(kept + [i.nodeid for i in dropped]) == sorted(IDS)
        return kept
    return run


def test_every_test_runs_without_the_variables(select):
    assert select() == IDS


def test_cases_keeps_the_first_ones_of_each_function(select):
    assert select(KELP_TEST_CASES="1") == ["a.py::t[x]", "a.py::u", "b.py::t[x]", "b.py::C::t[x-1]"]
    assert select(KELP_TEST_CASES="2") == [i for i in IDS if i != "a.py::t[z]"]


def test_shards_cut_the_shorter_set_without_a_loss(select):
    parts = [select(KELP_TEST_CASES="1", KELP_TEST_SHARD=f"{i}/3") for i in range(3)]
    assert sorted(sum(parts, [])) == sorted(["a.py::t[x]", "a.py::u", "b.py::t[x]", "b.py::C::t[x-1]"])


def test_a_shard_holds_whole_files(select):
    for count in (2, 3, 5, 8):
        parts = [select(KELP_TEST_SHARD=f"{i}/{count}") for i in range(count)]
        for name in ("a.py", "b.py"):
            assert sum(any(i.startswith(name) for i in part) for part in parts) == 1, (count, name)


@pytest.mark.parametrize("env", [{"KELP_TEST_CASES": "0"}, {"KELP_TEST_CASES": "two"}, {"KELP_TEST_SHARD": "3/3"}])
def test_wrong_values_are_refused(select, env):
    with pytest.raises(ValueError, match=next(iter(env))):
        select(**env)
