"""Verify saved supplementary statistics without training or writing results."""
from pathlib import Path
import itertools

import numpy as np
import pandas as pd

from scripts import rebuttal_inputs as inputs
from scripts.run_rebuttal import paired, features, fit_ridge, infer_ridge, row
from src.utils import array_hash, stable_seed

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/rebuttal"
METRICS = ["E_c", "E_w", "E_x", "edge_mae"]


def read(path):
    return pd.read_csv(RESULT / path)


def equal(actual, expected, keys):
    common = list(expected.columns)
    actual = actual[common].sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-9, atol=1e-11)


def flat_stats(frame, keys, columns):
    data = frame.groupby(keys)[columns].agg(["mean", "std"])
    data.columns = ["_".join(col) for col in data.columns]
    return data.reset_index()


def graph_summary(frame, keys):
    return flat_stats(frame.groupby([*keys, "graph_id"], as_index=False)[METRICS].mean(),
                      keys, METRICS)


def check_pair(source, saved, seed, extra=()):
    records = []
    groups = source.groupby(list(extra)) if extra else [((), source)]
    for labels, df in groups:
        if not isinstance(labels, tuple):
            labels = (labels,)
        subset = saved
        for col, val in zip(extra, labels):
            subset = subset[subset[col] == val]
        contrasts = list(dict.fromkeys(zip(subset.candidate, subset.reference)))
        records.extend(dict(x, **dict(zip(extra, labels))) for x in paired(
            df, contrasts, {"seed": seed, "bootstrap": 5000}))
    fresh = pd.DataFrame(records)
    keys = [*extra, "dataset", "ratio", "candidate", "reference", "metric"]
    equal(fresh, saved, keys)
    # Independently check exact sign enumeration for every applicable row.
    for record in saved[saved.signflip == "exact"].itertuples():
        data = source[(source.dataset == record.dataset) & (source.ratio == record.ratio)]
        for col in extra:
            data = data[data[col] == getattr(record, col)]
        wide = data.groupby(["graph_id", "method"])[record.metric].mean().unstack()
        differences = (wide[record.candidate] - wide[record.reference]).dropna().to_numpy()
        means = [abs(np.dot(signs, differences) / len(differences))
                 for signs in itertools.product((-1, 1), repeat=len(differences))]
        assert len(differences) == record.graphs
        np.testing.assert_allclose(record.p, np.mean(np.array(means) >=
                                   abs(differences.mean()) - 1e-12))


def main():
    base_keys = ["dataset", "ratio", "method"]
    for stage, name in (("synthetic", "synthetic"), ("metr", "METR-LA")):
        manifest = read(f"{stage}/graph_manifest.csv")
        dev = manifest[manifest.split == "development"]
        test = manifest[manifest.split == "test"]
        assert set(dev.graph_sha256).isdisjoint(test.graph_sha256)
        assert len(dev.graph_sha256.unique()) == (20 if stage == "synthetic" else 4)
        original = test.set_index(["graph_id", "rep", "ratio"]).mask_sha256
        for experiment in ("e1", "e2"):
            data = read(f"{stage}/{experiment}_scenarios.csv")
            incoming = data.set_index(["graph_id", "rep", "ratio"])
            assert (incoming.mask_sha256 == original.reindex(incoming.index)).all()
            for reducer in ("mean", "std"):
                field = "summary" if reducer == "mean" else "sd"
                result = data.groupby(base_keys, as_index=False)[METRICS].agg(reducer)
                equal(result, read(f"{stage}/{experiment}_{field}.csv"), base_keys)
            check_pair(data, read(f"{stage}/{experiment}_paired.csv"), 2026120201)
        scope = f"followup/{name}"
        for experiment in ("e5", "e7"):
            data = read(f"{scope}/{experiment}_scenarios.csv")
            incoming = data.set_index(["graph_id", "rep", "ratio"])
            assert (incoming.mask_sha256 == original.reindex(incoming.index)).all()
            equal(graph_summary(data, base_keys), read(f"{scope}/{experiment}_summary.csv"), base_keys)
            check_pair(data, read(f"{scope}/{experiment}_paired.csv"), 2026120202)
        cv = read(f"{scope}/e5_cv.csv")
        assert set(cv.seed) == {2026120211, 2026120212, 2026120213}
        for method, d in cv.groupby("method"):
            assert d.groupby("graph_id").fold.nunique().eq(1).all()
            assert set(d.graph_id) == set(dev.graph_id)
            means = d.groupby("candidate").E_w.mean()
            budget = read(f"{scope}/e5_budget.csv")
            assert budget[budget.method == method].candidate.eq(means.idxmin()).all()
        e5 = read(f"{scope}/e5_scenarios.csv")
        e5 = e5[(e5.seed != -1) | (e5.method == "Visible-Ridge")]
        seed_keys = [*base_keys, "seed"]
        cols = ["E_c", "E_w", "E_x"]
        seed_means = e5.groupby(seed_keys, as_index=False)[cols].mean()
        equal(seed_means, read(f"{scope}/e5_seed_means.csv"), seed_keys)
        equal(seed_means.groupby(base_keys, as_index=False)[cols].std(),
              read(f"{scope}/e5_seed_sd.csv"), base_keys)
        data = read(f"{scope}/e6_scenarios.csv")
        sample = read(f"{scope}/e6_samples.csv")
        assert not sample.duplicated(["fraction", "graph_ids"]).any()
        membership = {str(gid): len(group) for gid, group in dev.groupby("graph_id")}
        for sample_row in sample.itertuples():
            selected = sample_row.graph_ids.split()
            assert len(selected) == sample_row.development_graphs
            assert sum(membership[x] for x in selected) == sample_row.development_scenarios
        keys = ["dataset", "fraction", "ratio", "draw"]
        draw = data.groupby(keys, as_index=False)[["E_w", "E_x"]].mean()
        equal(draw, read(f"{scope}/e6_draws.csv"), keys)
        equal(flat_stats(draw, keys[:-1], ["E_w", "E_x"]),
              read(f"{scope}/e6_summary.csv"), keys[:-1])
        e9 = read(f"{scope}/e9_cv.csv")
        assert set(e9.graph_id) == set(dev.graph_id)
        assert e9.groupby("graph_id").fold.nunique().eq(1).all()
        keys = ["dataset", "alpha"]
        equal(graph_summary(e9, keys), read(f"{scope}/e9_summary.csv"), keys)
        print(f"{name}: baseline masks, dev/test disjointness, E1/E2/E5/E6/E7/E9 aggregates checked")
    scale = read("scale/e3_scale_scenarios.csv")
    key = ["nodes", "candidates", "ratio", "method"]
    target = read("scale/e3_scale_summary.csv")
    assert (scale.candidates == scale.nodes * (scale.nodes - 1)).all()
    equal(scale.groupby(key, as_index=False)[list(target.columns.difference(key))].mean(),
          target, key)
    bound = read("bounds/e4_bound_scenarios.csv")
    for record in read("bounds/e4_bound_summary.csv").itertuples():
        b = bound[record.bound + "_delta"] < -1e-12
        e = bound[record.error + "_delta"] < -1e-12
        assert (b.sum(), e.sum(), (b & e).sum(), (b & ~e).sum(), (~b & e).sum(),
                (~b & ~e).sum()) == (record.tighter, record.error_lower, record.both,
                                   record.bound_only, record.error_only, record.neither)
        np.testing.assert_allclose([bound[record.bound + "_delta"].mean(),
                                    bound[record.error + "_delta"].mean()],
                                   [record.mean_bound_delta, record.mean_error_delta])
    aggregate = read("aggregate/aggregate_basic_scenarios.csv")
    keys = ["method", "projection"]
    equal(aggregate.groupby(keys, as_index=False)[["E_w", "E_x"]].mean(),
          read("aggregate/aggregate_basic_summary.csv"), keys)
    e8 = read("followup/e8_scenarios.csv")
    keys = ["mechanism", "ratio", "training", "method"]
    equal(graph_summary(e8, keys), read("followup/e8_summary.csv"), keys)
    e8_mod = pd.concat([e8[e8.training.isin([regime, "paper-frozen"])].assign(training=regime)
                       for regime in ("uniform-transfer", "matched-mechanism")])
    check_pair(e8_mod, read("followup/e8_paired.csv"), 2026120202,
               ("mechanism", "training"))
    data, graphs = inputs.fixture("structured_inputs.npz")
    dev = [g for g in inputs.synthetic() if g.split == "development"]
    assert {array_hash(g.truth) for g in dev}.isdisjoint(array_hash(g.truth) for g in graphs)
    fitted = fit_ridge(dev, [g.completed for g in dev], 1, True)
    replay = [dict(row(g, "ASGC", infer_ridge(g, g.completed, fitted, True),
                       completed=g.completed), mechanism=name)
              for name, g in zip(data["mechanism"], graphs)]
    keys = ["mechanism", "graph_id", "ratio", "method"]
    expected = e8[e8.method == "ASGC"][[*keys, *METRICS, "mask_sha256"]]
    equal(pd.DataFrame(replay), expected, keys)
    print("AggregateBasic, E3/E4, and all nine E8 conditions checked")


if __name__ == "__main__":
    main()

