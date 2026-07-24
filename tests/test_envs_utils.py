"""Unit tests for ``symbolicregression/envs/utils.py``.

Loaded directly from file to avoid importing the heavy ``envs`` package init.
"""

import pytest

from conftest import load_module_from_path

envs_utils = load_module_from_path("_envs_utils", "symbolicregression/envs/utils.py")

zip_dic = envs_utils.zip_dic
unsqueeze_dic = envs_utils.unsqueeze_dic
squeeze_dic = envs_utils.squeeze_dic
chunks = envs_utils.chunks
getSizeOfNestedList = envs_utils.getSizeOfNestedList


class TestZipDic:
    def test_merges_flat_dicts(self):
        result = zip_dic([{"a": 1, "b": 2}, {"a": 3, "b": 4}])
        assert result == {"a": [1, 3], "b": [2, 4]}

    def test_missing_keys_only_collect_present_values(self):
        result = zip_dic([{"a": 1}, {"b": 2}])
        assert result == {"a": [1], "b": [2]}

    def test_empty_input(self):
        assert zip_dic([]) == {}

    def test_nested_dicts_are_recursively_zipped(self):
        result = zip_dic([{"x": {"n": 1}}, {"x": {"n": 2}}])
        assert result == {"x": {"n": [1, 2]}}


class TestSqueezeRoundTrip:
    def test_unsqueeze_wraps_values_in_lists(self):
        assert unsqueeze_dic({"a": 1, "b": 2}) == {"a": [1], "b": [2]}

    def test_squeeze_takes_first_element(self):
        assert squeeze_dic({"a": [1, 2], "b": [3]}) == {"a": 1, "b": 3}

    def test_unsqueeze_then_squeeze_is_identity(self):
        original = {"a": 1, "b": {"c": 2}}
        assert squeeze_dic(unsqueeze_dic(original)) == original

    def test_nested_unsqueeze(self):
        assert unsqueeze_dic({"a": {"b": 5}}) == {"a": {"b": [5]}}


class TestChunks:
    def test_even_split(self):
        assert list(chunks([1, 2, 3, 4], 2)) == [[1, 2], [3, 4]]

    def test_uneven_split_last_chunk_shorter(self):
        assert list(chunks([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]

    def test_chunk_bigger_than_list(self):
        assert list(chunks([1, 2], 10)) == [[1, 2]]

    def test_empty_list(self):
        assert list(chunks([], 3)) == []


class TestGetSizeOfNestedList:
    def test_flat_list(self):
        assert getSizeOfNestedList([1, 2, 3]) == 3

    def test_nested_list(self):
        assert getSizeOfNestedList([1, [2, 3], [4, [5, 6]]]) == 6

    def test_empty(self):
        assert getSizeOfNestedList([]) == 0

    def test_deeply_nested(self):
        assert getSizeOfNestedList([[[[1]]], 2]) == 2
