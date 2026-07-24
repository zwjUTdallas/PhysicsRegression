"""Unit tests for the operator lookup tables.

Covers ``symbolicregression/envs/operators.py`` and
``symbolicregression/GA/operators.py``. These are loaded directly from file to
avoid importing the heavy package inits.
"""

from conftest import load_module_from_path

envs_ops = load_module_from_path("_envs_operators", "symbolicregression/envs/operators.py")
ga_ops = load_module_from_path("_ga_operators", "symbolicregression/GA/operators.py")


class TestEnvsOperators:
    def test_all_operators_is_union(self):
        expected = {**envs_ops.operators_real, **envs_ops.operators_extra}
        assert envs_ops.all_operators == expected

    def test_real_and_extra_do_not_overlap(self):
        assert set(envs_ops.operators_real).isdisjoint(envs_ops.operators_extra)

    def test_arities_are_one_or_two(self):
        for arity in envs_ops.all_operators.values():
            assert arity in (1, 2)

    def test_known_binary_and_unary_arities(self):
        assert envs_ops.operators_real["add"] == 2
        assert envs_ops.operators_real["sin"] == 1
        assert envs_ops.operators_extra["pow"] == 2

    def test_math_constants_contents(self):
        assert envs_ops.math_constants == ["E", "pi", "euler_gamma", "CONSTANT"]

    def test_binary_complex_keys_are_binary_operators(self):
        # Every key in binary_complex_dic must be a real binary operator or pow.
        for name in envs_ops.binary_complex_dic:
            assert envs_ops.all_operators[name] == 2

    def test_unary_complex_keys_are_unary_operators(self):
        for name in envs_ops.unary_complex_dic:
            assert envs_ops.all_operators[name] == 1

    def test_complexity_weights_are_positive_ints(self):
        for weight in envs_ops.unary_complex_dic.values():
            assert isinstance(weight, int) and weight > 0


class TestGAOperators:
    def test_binary_ops_are_subset_of_env_binary(self):
        for name in ga_ops.BINARY_OP:
            assert envs_ops.all_operators[name] == 2

    def test_unary_ops_are_subset_of_env_unary(self):
        for name in ga_ops.UNARY_OP:
            assert envs_ops.all_operators[name] == 1

    def test_special_op_tables_present(self):
        assert ga_ops.SKELETON_OP == {"skeleton": 1}
        assert ga_ops.SETTING_OP == {"empty": 1}

    def test_all_ga_weights_are_one(self):
        for table in (ga_ops.BINARY_OP, ga_ops.UNARY_OP):
            assert set(table.values()) == {1}
