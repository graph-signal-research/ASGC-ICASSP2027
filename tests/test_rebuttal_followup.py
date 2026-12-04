from dataclasses import replace

import numpy as np

from scripts.rebuttal_inputs import Graph
from scripts.run_rebuttal_followup import folds, visible_features


def example(graph_id, ratio):
    truth = np.array([[0, .2, .5], [.8, 0, .4], [.7, .2, 0]])
    mask = np.array([[False, True, False], [False, False, True], [True, False, False]])
    return Graph(graph_id, ratio, 0, "development", truth, mask,
                 np.ones((3, 2)), np.ones((3, 6, 4)), np.zeros((3, 3)))


def test_folds_keep_all_scenarios_for_graph_together():
    graphs = [example(str(i), ratio) for i in range(5) for ratio in (.4, .7)]
    held_ids = []
    for train, validation in folds(graphs):
        ids = {g.graph_id for g in validation}
        assert ids.isdisjoint(g.graph_id for g in train)
        assert len(validation) == 2 * len(ids)
        held_ids.extend(ids)
    assert sorted(held_ids) == list("01234")


def test_visible_regression_features_ignore_hidden_weights_and_completed_matrix():
    g = example("a", .4)
    perturbed = replace(g, truth=np.where(g.observed, g.truth, .99),
                        completed=np.ones((3, 3)))
    np.testing.assert_array_equal(visible_features(g), visible_features(perturbed))
