"""Unit tests for ``symbolicregression/GA/utils.py`` recorder classes."""

import os
from types import SimpleNamespace

import pytest

from symbolicregression.GA.utils import DataRecorder, TimeRecorder


def make_individual(node, loss):
    return SimpleNamespace(node=node, loss=loss)


class TestTimeRecorder:
    def test_initial_buckets(self):
        tr = TimeRecorder()
        assert tr.timerecorder1 == {
            "evolve": 0,
            "simplify": 0,
            "optimize": 0,
            "migration": 0,
        }
        assert tr.timerecorder2 == {}

    def test_record_accumulates_known_item(self):
        tr = TimeRecorder()
        tr.record("evolve", 1.0)
        tr.record("evolve", 2.5)
        assert tr.timerecorder1["evolve"] == 3.5

    def test_record_unknown_item_goes_to_second_bucket(self):
        tr = TimeRecorder()
        tr.record("custom", 2.0)
        tr.record("custom", 1.0)
        assert tr.timerecorder2 == {"custom": 3.0}
        # Known buckets untouched.
        assert tr.timerecorder1["evolve"] == 0

    def test_write_in_creates_file_with_totals(self, tmp_path):
        tr = TimeRecorder()
        tr.record("evolve", 1.5)
        tr.record("custom", 4.0)
        out = tmp_path / "times.txt"
        tr.write_in(str(out))
        content = out.read_text()
        assert "evolve:1.500000" in content
        assert "custom:4.000000" in content


class TestDataRecorder:
    def test_new_epoch_and_population(self):
        dr = DataRecorder()
        dr.new_epoch()
        pop = [make_individual("x", 0.5), make_individual("y", 0.3)]
        dr.new_population(pop)
        stored = dr.datarecorder[-1][-1]["populations"]["original"]
        assert stored == [("x", 0.5), ("y", 0.3)]

    def test_record_population_adds_named_entry(self):
        dr = DataRecorder()
        dr.new_epoch()
        pop = [make_individual("x", 0.5)]
        dr.new_population(pop)
        dr.record_population([make_individual("z", 0.1)], "after")
        assert dr.datarecorder[-1][-1]["populations"]["after"] == [("z", 0.1)]

    def test_record_mutation(self):
        dr = DataRecorder()
        dr.new_epoch()
        dr.new_population([make_individual("x", 0.5)])
        dr.record_mutation(
            "mut", make_individual("x", 0.5), make_individual("2*x", 0.4)
        )
        muts = dr.datarecorder[-1][-1]["mutations"]
        assert muts == [["mut", "x", 0.5, "2*x", 0.4]]

    def test_record_simplify_before_after(self):
        dr = DataRecorder()
        dr.new_epoch()
        dr.new_population([make_individual("x", 0.5)])
        dr.record_simplify(make_individual("x+0", 0.1), "before")
        dr.record_simplify(make_individual("x", 0.1), "after")
        assert dr.datarecorder[-1][-1]["simplifys"] == [["x+0", "x"]]

    def test_record_optimize_before_after(self):
        dr = DataRecorder()
        dr.new_epoch()
        dr.new_population([make_individual("x", 0.5)])
        dr.record_optimize(make_individual("x", 0.5), "before")
        dr.record_optimize(make_individual("1.0*x", 0.4), "after")
        assert dr.datarecorder[-1][-1]["optimizes"] == [["x", 0.5, "1.0*x", 0.4]]

    def test_record_cross(self):
        dr = DataRecorder()
        dr.new_epoch()
        dr.new_population([make_individual("x", 0.5)])
        p1 = make_individual("a", 0.1)
        p2 = make_individual("b", 0.2)
        c1 = make_individual("c", 0.3)
        c2 = make_individual("d", 0.4)
        dr.record_cross(p1, p2, c1, c2)
        entry = dr.datarecorder[-1][-1]["mutations"][0]
        # record_cross stores str(individual) and each individual's loss,
        # interleaved parent1, parent2, child1, child2.
        assert entry[0] == "crossover"
        assert entry[1] == str(p1)
        assert entry[2] == 0.1
        assert entry[3] == str(p2)
        assert entry[4] == 0.2
        assert entry[5] == str(c1)
        assert entry[6] == 0.3
        assert entry[7] == str(c2)
        assert entry[8] == 0.4

    def test_write_in_uses_epoch_population_suffix(self, tmp_path):
        dr = DataRecorder()
        dr.new_epoch()
        dr.new_population([make_individual("x", 0.5)])
        dr.record_mutation(
            "mut", make_individual("x", 0.5), make_individual("2*x", 0.4)
        )
        base = tmp_path / "record.txt"
        dr.write_in(str(base))
        expected = tmp_path / "record0_0.txt"
        assert expected.exists()
        text = expected.read_text()
        assert "epoch:0, population:0" in text
