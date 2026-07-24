# testset_rank_split.py
# split the testing dataset into simple/medium/hard level

import json

import numpy as np
import pandas as pd

from common import build_generator, compute_maxi_corr

np.seterr(all="ignore")


test_rank = False
feynman_rank = True


num_datapoints = 40


if test_rank:

    ########## INITIALIZE ##########

    with open("./data/exprs_train.json", "r") as fi:
        exprs_train = json.load(fi)
    with open("./data/exprs_test.json", "r") as fi:
        exprs_test = json.load(fi)

    generator = build_generator()

    ########## COMPUTE ##########

    maxi_corr = compute_maxi_corr(
        exprs_train, exprs_test, generator, num_datapoints
    )

    # about 800 formulas has corrs > 0.95
    # about 300 formulas has 0.95 >= corrs > 0.8
    # about 200 formulas has corrs <= 0.8

    exprs_simple = []
    exprs_midium = []
    exprs_hard = []

    for c, e in zip(maxi_corr, exprs_test):
        if c > 0.95:
            exprs_simple.append(e)
        elif c > 0.8:
            exprs_midium.append(e)
        else:
            exprs_hard.append(e)

    exprs_test_ranked = exprs_simple[:200] + exprs_midium[:200] + exprs_hard[:200]

    assert len(exprs_test_ranked) == 600

    with open("./data/exprs_test_ranked.json", "w") as fi:
        json.dump(exprs_test_ranked, fi)


if feynman_rank:

    ########## INITIALIZE ##########

    with open("./data/exprs_train.json", "r") as fi:
        exprs_train = json.load(fi)
    exprs_test = pd.read_excel("./data/FeynmanEquations.xlsx")
    exprs_test = list(exprs_test["Formula"])

    for i in range(len(exprs_test)):
        exprs_test[i] = exprs_test[i].replace("COS", "cos")

    generator = build_generator()

    ########## COMPUTE ##########

    maxi_corr = compute_maxi_corr(
        exprs_train, exprs_test, generator, num_datapoints
    )

    print(maxi_corr)

    for i, (c, e) in enumerate(zip(maxi_corr, exprs_test)):
        print(i, np.round(c, 3), e)
