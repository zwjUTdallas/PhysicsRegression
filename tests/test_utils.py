"""Unit tests for ``symbolicregression/utils.py``."""

import argparse
import time

import pytest

from symbolicregression.utils import AttrDict, MyTimeoutError, bool_flag, timeout


class TestBoolFlag:
    @pytest.mark.parametrize("value", ["off", "false", "0", "OFF", "False", "FALSE"])
    def test_falsy_strings(self, value):
        assert bool_flag(value) is False

    @pytest.mark.parametrize("value", ["on", "true", "1", "ON", "True", "TRUE"])
    def test_truthy_strings(self, value):
        assert bool_flag(value) is True

    @pytest.mark.parametrize("value", ["", "yes", "no", "2", "maybe"])
    def test_invalid_raises(self, value):
        with pytest.raises(argparse.ArgumentTypeError):
            bool_flag(value)


class TestAttrDict:
    def test_attribute_access_matches_items(self):
        d = AttrDict({"a": 1, "b": 2})
        assert d.a == 1
        assert d.b == 2
        assert d["a"] == 1

    def test_set_attribute_updates_item(self):
        d = AttrDict()
        d.x = 42
        assert d["x"] == 42

    def test_set_item_updates_attribute(self):
        d = AttrDict()
        d["y"] = 7
        assert d.y == 7

    def test_is_a_dict(self):
        d = AttrDict({"a": 1})
        assert isinstance(d, dict)
        assert list(d.keys()) == ["a"]

    def test_kwargs_constructor(self):
        d = AttrDict(a=1, b=2)
        assert d.a == 1 and d.b == 2


class TestTimeout:
    def test_returns_result_when_fast(self):
        @timeout(2)
        def add(a, b):
            return a + b

        assert add(2, 3) == 5

    def test_preserves_function_metadata(self):
        @timeout(2)
        def documented():
            """docstring."""
            return 1

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "docstring."

    def test_raises_on_timeout(self):
        @timeout(1)
        def slow():
            time.sleep(3)
            return "done"

        with pytest.raises(MyTimeoutError):
            slow()

    def test_myTimeoutError_is_base_exception(self):
        # Deliberately not an ``Exception`` so broad ``except Exception``
        # blocks don't swallow the timeout signal.
        assert issubclass(MyTimeoutError, BaseException)
        assert not issubclass(MyTimeoutError, Exception)
