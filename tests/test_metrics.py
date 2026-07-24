"""Unit tests for ``symbolicregression/metrics.py``."""

import numpy as np
import pytest
import sympy as sp

from symbolicregression.metrics import (
    cal_sym_acc,
    compute_metrics,
    expr_to_prefix,
    prefix_to_infix,
    reduce_abs,
    value_approximate,
)


class TestComputeMetrics:
    def test_empty_metric_string_returns_empty_dict(self):
        assert compute_metrics({"true": [], "predicted": []}, "") == {}

    def test_r2_perfect_prediction(self):
        true = [np.array([1.0, 2.0, 3.0])]
        pred = [np.array([1.0, 2.0, 3.0])]
        result = compute_metrics({"true": true, "predicted": pred}, "r2")
        assert result["r2"] == [1.0]

    def test_r2_none_prediction_is_nan(self):
        true = [np.array([1.0, 2.0, 3.0])]
        result = compute_metrics({"true": true, "predicted": [None]}, "r2")
        assert np.isnan(result["r2"][0])

    def test_r2_zero_clamps_negative(self):
        true = [np.array([1.0, 2.0, 3.0])]
        pred = [np.array([3.0, 2.0, 1.0])]  # negative r2
        result = compute_metrics({"true": true, "predicted": pred}, "r2_zero")
        assert result["r2_zero"][0] == 0

    def test_mse_zero_for_perfect(self):
        true = [np.array([1.0, 2.0, 3.0])]
        pred = [np.array([1.0, 2.0, 3.0])]
        result = compute_metrics({"true": true, "predicted": pred}, "_mse")
        assert result["_mse"] == [0.0]

    def test_accuracy_l1_perfect(self):
        true = [np.array([1.0, 2.0, 3.0])]
        pred = [np.array([1.0, 2.0, 3.0])]
        result = compute_metrics({"true": true, "predicted": pred}, "accuracy_l1")
        assert result["accuracy_l1"] == [1.0]

    def test_multiple_metrics_at_once(self):
        true = [np.array([1.0, 2.0, 3.0])]
        pred = [np.array([1.0, 2.0, 3.0])]
        result = compute_metrics({"true": true, "predicted": pred}, "r2,_mse")
        assert result["r2"] == [1.0]
        assert result["_mse"] == [0.0]

    def test_two_dimensional_arrays_are_flattened(self):
        true = [np.array([[1.0], [2.0], [3.0]])]
        pred = [np.array([[1.0], [2.0], [3.0]])]
        result = compute_metrics({"true": true, "predicted": pred}, "r2")
        assert result["r2"] == [1.0]


class TestPrefixToInfix:
    def test_binary_operator(self):
        assert prefix_to_infix("+,x,y") == "((x) + (y))"

    def test_unary_operator(self):
        assert prefix_to_infix("exp,x") == "exp(x)"

    def test_nested_expression(self):
        assert prefix_to_infix("*,+,x,y,z") == "((((x) + (y))) * (z))"

    def test_leaf_only(self):
        assert prefix_to_infix("x") == "x"


class TestExprToPrefix:
    def test_addition(self):
        assert expr_to_prefix(sp.parse_expr("x + y")) == "+,x,y"

    def test_atom(self):
        assert expr_to_prefix(sp.Symbol("x")) == "x"

    def test_accepts_string_input(self):
        # Strings are parsed internally.
        assert expr_to_prefix("x*y") == "*,x,y"


class TestValueApproximate:
    def test_rounds_near_integer_coefficient(self):
        result = value_approximate(sp.parse_expr("1.0000001*x"))
        assert result == sp.Symbol("x")

    def test_nan_returns_zero(self):
        assert value_approximate(sp.nan) == sp.Integer(0)


class TestReduceAbs:
    def test_removes_abs_wrapper(self):
        x = sp.Symbol("x")
        assert reduce_abs(sp.Abs(x)) == x


class TestCalSymAcc:
    def test_identical_expressions(self):
        assert cal_sym_acc(["x + y"], ["x + y"]) == [1]

    def test_constant_multiple_counts_as_symbolic_match(self):
        # Predictions equal up to a multiplicative constant are accepted.
        assert cal_sym_acc(["2*x"], ["x"]) == [1]

    def test_different_expressions(self):
        assert cal_sym_acc(["x"], ["y"]) == [0]

    def test_zero_prediction_scores_zero(self):
        assert cal_sym_acc(["nan"], ["x"]) == [0]
