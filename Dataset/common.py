# common.py
# Shared utilities for the dataset preprocessing / splitting scripts.

import os
import sys
import warnings

import numpy as np


def silence_warnings():
    """Silence the noisy torch/functorch warnings shared across scripts."""
    warnings.filterwarnings(
        "ignore", message="masked_fill_ received a mask with dtype torch.uint8"
    )
    warnings.filterwarnings(
        "ignore", message="We've integrated functorch into PyTorch.*"
    )
    warnings.filterwarnings(
        "ignore", message="This overload of add_ is deprecated:*"
    )


def build_generator():
    """Build the environment generator from the default command-line parser."""
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from parsers import get_parser
    from symbolicregression.envs import build_env

    parser = get_parser()
    params = parser.parse_args()
    env = build_env(params)
    return env.generator


def bool_to_int(bool):
    _bool = bool.astype(np.int32)
    _str = "".join(list(map(str, _bool)))
    return int(_str, 2)


def r2_matrix(A, B=None):
    if B is not None:
        A = np.concatenate((A, B), axis=0)
    numer = np.sum((A[:, None, :] - A[None, :, :]) ** 2, axis=2)
    denom = np.sum((A - np.mean(A, axis=1).reshape((-1, 1))) ** 2, axis=1)
    return 1 - numer / denom


def exchange_node(tree):
    dfs_stack = [tree]
    while dfs_stack:
        current_node = dfs_stack.pop(0)
        if len(current_node.children) != 2:
            pass
        elif len(current_node.children[0]) > len(current_node.children[1]) and\
            current_node.value != "sub":
            current_node.children = [
                current_node.children[1],
                current_node.children[0]
            ]
        dfs_stack.extend(current_node.children)


def make_xs(num_datapoints, max_variables=10, rng=np.random):
    """Sample input points for up to ``max_variables`` variables.

    Points close to zero are nudged away to avoid numerical issues, matching
    the original per-script behaviour.
    """
    xs = [
        rng.normal(0, 3, size=(num_datapoints, i))
        for i in range(1, max_variables + 1)
    ]
    for i in range(len(xs)):
        xs[i][abs(xs[i]) < 0.2] *= 2
        xs[i][abs(xs[i]) < 0.05] += 0.05 * np.sign(xs[i][abs(xs[i]) < 0.05])
    return xs


def compute_features(exprs, generator, xs, num_datapoints):
    """Evaluate each expression on the sampled points.

    Returns ``(nums, bs, ys)`` where ``nums`` is the variable count per
    expression, ``bs`` encodes the NaN pattern of the outputs and ``ys`` holds
    the (NaN-zeroed) output values.
    """
    nums = []
    bs = []
    ys = np.empty(shape=(len(exprs), num_datapoints))

    for i, expr in enumerate(exprs):
        node, v = generator.infix_to_node(expr)
        exchange_node(node)

        num = len(v)
        x = xs[num - 1]
        y = node.val(x).reshape((-1))
        y[abs(y) > 1e50] = np.nan
        n = np.isnan(y)
        b = bool_to_int(n)
        y[np.isnan(y)] = 0

        nums.append(num)
        bs.append(b)
        ys[i] = y.copy()

    return np.array(nums), np.array(bs), ys


def compute_maxi_corr(exprs_train, exprs_test, generator, num_datapoints=40):
    """Compute, for every test expression, its maximum correlation with any
    training expression (used to rank test difficulty).
    """
    xs = make_xs(num_datapoints)
    nums, bs, ys = compute_features(exprs_test, generator, xs, num_datapoints)
    nums_train, bs_train, ys_train = compute_features(
        exprs_train, generator, xs, num_datapoints
    )

    maxi_corr = np.zeros((len(exprs_test)))

    corr_types = set(
        [
            str(n1) + "_" + str(n2) for n1, n2 in zip(nums, bs)
        ] + [
            str(n1) + "_" + str(n2) for n1, n2 in zip(nums_train, bs_train)
        ]
    )

    for corr_type in corr_types:
        n1, n2 = corr_type.split("_")

        idx_train = np.logical_and(nums_train == int(n1), bs_train == int(n2))
        train_feature = ys_train[idx_train]

        idx_test = np.logical_and(nums == int(n1), bs == int(n2))
        test_feature = ys[idx_test]

        if len(train_feature) == 0 or len(test_feature) == 0:
            continue
        if n2 == str(int("1" * num_datapoints, 2)):
            continue

        flag = False
        res_train = train_feature.shape[0]
        eval_train = 0
        while not flag:
            _train_feature = train_feature[eval_train:eval_train + min(10000, res_train)]

            _corrs = r2_matrix(_train_feature, test_feature)
            _corrs_log = r2_matrix(
                np.log(np.abs(_train_feature) + 1e-100),
                np.log(np.abs(test_feature) + 1e-100),
            )

            _corrs_outer = _corrs[len(_train_feature):, :-len(test_feature)]
            _corrs_log_outer = _corrs_log[len(_train_feature):, :-len(test_feature)]

            _corrs_outer = np.max(_corrs_outer, axis=-1)
            _corrs_log_outer = np.max(_corrs_log_outer, axis=-1)

            _corrs_outer = np.minimum(_corrs_outer, _corrs_log_outer)

            _corrs_maxi = np.zeros((len(exprs_test)))
            _corrs_maxi[idx_test] = _corrs_outer

            maxi_corr = np.maximum(maxi_corr, _corrs_maxi)

            eval_train += min(10000, res_train)
            res_train -= 10000
            if res_train <= 0:
                flag = True

    return maxi_corr
