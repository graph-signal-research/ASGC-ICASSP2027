import numpy as np
import torch

from scripts.run_rebuttal import features, row
from scripts.rebuttal_inputs import Graph
from src.models.rebuttal import DirectNodeModel, low_rank_completion, mean_completions


def example():
    rng = np.random.default_rng(8)
    truth = rng.random((5, 5))
    np.fill_diagonal(truth, 0)
    observed = rng.random((5, 5)) < 0.5
    np.fill_diagonal(observed, False)
    completed = np.where(observed, truth, 0.4)
    np.fill_diagonal(completed, 0)
    return Graph("toy", 0.4, 0, "test", truth, observed, rng.random((5, 12)),
                 rng.random((5, 6, 4)), completed)


def test_predictors_do_not_depend_on_hidden_truth():
    g = example()
    changed = Graph(g.graph_id, g.ratio, g.rep, g.split,
                    np.where(g.observed, g.truth, 1 - g.truth),
                    g.observed, g.features, g.signals, g.completed)
    np.testing.assert_array_equal(features(g, g.completed)["x"], features(changed, g.completed)["x"])
    x = torch.tensor(g.features, dtype=torch.float32)
    mask = torch.tensor(g.observed)
    model = DirectNodeModel(12, 24)
    a = torch.tensor(g.visible, dtype=torch.float32)
    b = torch.tensor(changed.visible, dtype=torch.float32)
    torch.testing.assert_close(model(x, a, mask), model(x, b, mask))
    c = model(x, a, mask).detach().numpy()
    assert np.all(c >= g.visible.sum(0) - 1e-6)
    assert np.all(c <= g.visible.sum(0) + len(c) - 1 - g.observed.sum(0) + 1e-6)
    w = model(x, a, mask, weight=True).detach().numpy()
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-6)
    record = row(g, "Direct-Weight", weights=w)
    assert record["E_c"] is None and record["edge_mae"] is None


def test_completed_matrices_preserve_observed_weights_and_support():
    g = example()
    completions = (*mean_completions(g.visible, g.observed),
                   low_rank_completion(g.visible, g.observed, 3, 10, 0.1))
    for matrix in completions:
        np.testing.assert_array_equal(matrix[g.observed], g.truth[g.observed])
        np.testing.assert_array_equal(matrix.diagonal(), np.zeros(len(matrix)))
        assert np.all((matrix >= 0) & (matrix <= 1))

