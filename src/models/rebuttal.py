"""Direct predictors and a weighted directed matrix completion control."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DirectNodeModel(nn.Module):
    """Two message-passing layers over the visible directed weighted graph."""

    def __init__(self, input_dim, hidden):
        super().__init__()
        self.encode = nn.Linear(input_dim + 4, hidden)
        self.message = nn.Linear(3 * hidden, hidden)
        self.head = nn.Linear(3 * hidden, 1)

    def forward(self, features, observed_weights, observed, weight=False):
        incoming = observed_weights.sum(0)
        outgoing = observed_weights.sum(1)
        n = len(features)
        statistics = torch.stack(
            [incoming, outgoing, observed.sum(0), observed.sum(1)], dim=1
        ) / (n - 1)
        src_to_node = observed_weights.T / incoming.clamp_min(1e-8)[:, None]
        dst_to_node = observed_weights / outgoing.clamp_min(1e-8)[:, None]
        first = F.elu(self.encode(torch.cat([features, statistics], dim=1)))
        second = F.elu(self.message(
            torch.cat([first, src_to_node @ first, dst_to_node @ first], dim=1)
        ))
        score = self.head(
            torch.cat([second, src_to_node @ second, dst_to_node @ second], dim=1)
        ).squeeze(1)
        if weight:
            return score.softmax(0)
        return incoming + (n - 1 - observed.sum(0)) * score.sigmoid()


def mean_completions(visible, observed):
    support = ~np.eye(len(visible), dtype=bool)
    missing = support & ~observed
    mean = float(visible[observed].mean()) if observed.any() else 0.5
    count = observed.sum(0)
    node_mean = np.divide(visible.sum(0), count,
                          out=np.full(len(visible), mean), where=count > 0)
    return (np.where(missing, mean, visible),
            np.where(missing, node_mean[None, :], visible))


def low_rank_completion(visible, observed, rank, steps, shrinkage):
    """Hard rank cap and soft singular-value shrinkage with fixed observed entries."""
    estimate, _ = mean_completions(visible, observed)
    for _ in range(steps):
        left, singular, right = np.linalg.svd(estimate, full_matrices=False)
        shrunk = np.maximum(singular[:rank] - shrinkage, 0)
        estimate = (left[:, :rank] * shrunk) @ right[:rank]
        np.clip(estimate, 0, 1, out=estimate)
        np.fill_diagonal(estimate, 0)
        estimate[observed] = visible[observed]
    return estimate

