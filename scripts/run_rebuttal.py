"""Run the local ASGC rebuttal experiments from the fixed publication checkout."""
import argparse

import itertools
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
import sklearn
import torch
import yaml

from scripts import rebuttal_inputs as inputs
from scripts import run_metr_la_topology_disjoint as metr
from src import metrics
from src.models.asgc import fit_asgc, in_strength_features, normalized_weights, project_in_strength
from src.models.rebuttal import DirectNodeModel, low_rank_completion, mean_completions
from src.utils import array_hash, sha256_file, stable_seed

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("E_c", "E_w", "E_x", "edge_mae")


def save(table, out, name):
    pd.DataFrame(table).to_csv(out / (name + ".csv"), index=False, na_rep="N/A")


def features(g, completed):
    missing = ~np.eye(len(g.truth), dtype=bool) & ~g.observed
    visible = np.where(g.observed, g.visible, np.nan)
    return in_strength_features(visible, g.observed, missing, completed)


def row(g, method, strength=None, weights=None, completed=None, dataset="synthetic"):
    oracle = g.truth.sum(0)
    target_weights = normalized_weights(oracle)
    if weights is None:
        weights = normalized_weights(strength)
    if dataset == "METR-LA":
        delta = np.einsum("i,tij->tj", weights - target_weights, g.signals)
        signal_error = float(np.linalg.norm(delta, axis=1).mean())
    else:
        signal_error = metrics.weighted_l1_fused_signal_error(weights, target_weights, g.signals)
    missing = ~np.eye(len(g.truth), dtype=bool) & ~g.observed
    return dict(dataset=dataset, graph_id=g.graph_id, rep=g.rep, ratio=g.ratio,
                nodes=len(oracle), method=method,
                mask_sha256=array_hash(g.observed),
                E_c=None if strength is None else metrics.in_strength_error(strength, oracle),
                E_w=float(np.abs(weights - target_weights).sum()), E_x=signal_error,
                edge_mae=None if completed is None else metrics.missing_edge_mae(
                    completed, g.truth, missing))


def audit_aggregate(out):
    graphs = [g for g in inputs.synthetic() if g.split == "development"]
    prepared = [features(g, g.completed) for g in graphs]
    ratios = np.array([g.ratio for g in graphs])
    folds = np.empty(len(graphs), dtype=int)
    for ratio in np.unique(ratios):
        indices = np.flatnonzero(np.isclose(ratios, ratio))
        folds[indices] = np.arange(len(indices)) % 5
    variants = {"paper-three": (0, 1, 2), "historical-four": (1, 2, 3, 4),
                "BiasOnly": (), "AggregateFull": tuple(range(8))}
    rows = []
    for fold in range(5):
        train, holdout = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        targets = np.concatenate([graphs[i].truth.sum(0) - prepared[i]["raw_total"]
                                  for i in train])
        for name, cols in variants.items():
            blocks = [prepared[i]["x"][:, cols] for i in train]
            if cols:
                scaler, fitted = fit_asgc(blocks, [targets], 1.0)
            for i in holdout:
                item = prepared[i]
                correction = (fitted.predict(scaler.transform(item["x"][:, cols]))
                              if cols else targets.mean())
                unprojected = item["raw_total"] + correction
                projected = {
                    "historical-graph-wide": np.clip(unprojected, 0, len(unprojected) - 1),
                    "paper-node-wise": project_in_strength(unprojected, item["x"]),
                }
                for projection, strength in projected.items():
                    rows.append(dict(row(graphs[i], name, strength), fold=int(fold),
                                     projection=projection))
    df = pd.DataFrame(rows)
    summary = df.groupby(["method", "projection"], as_index=False)[["E_w", "E_x"]].mean()
    history = pd.read_csv(inputs.FIXTURES / "historical_aggregate_basic.csv")
    h4 = history[history.Method == "AggregateBasic"].set_index("scenario_id")
    new = df[(df.method == "historical-four") & (df.projection == "historical-graph-wide")].set_index("graph_id")
    if set(h4.index) != set(new.index):
        raise RuntimeError("Historical AggregateBasic scene IDs disagree")
    for key in ("E_w", "E_x"):
        np.testing.assert_allclose(new.loc[h4.index, key], h4["full_oracle_" + key],
                                   rtol=1e-10, atol=1e-12)
    save(rows, out, "aggregate_basic_scenarios")
    save(summary, out, "aggregate_basic_summary")
    print(summary.to_string(index=False), flush=True)
    return graphs


def fit_ridge(graphs, completions, alpha, residual):
    blocks = [features(g, c) for g, c in zip(graphs, completions)]
    targets = [g.truth.sum(0) - b["raw_total"] if residual else g.truth.sum(0)
               for g, b in zip(graphs, blocks)]
    return fit_asgc([b["x"] for b in blocks], targets, alpha)


def infer_ridge(g, completed, fitted, residual):
    f = features(g, completed)
    scaler, ridge = fitted
    head = ridge.predict(scaler.transform(f["x"]))
    return project_in_strength(head + f["raw_total"] if residual else head, f["x"])


def graph_tensor(g):
    return (torch.tensor(g.features, dtype=torch.float32),
            torch.tensor(g.visible, dtype=torch.float32),
            torch.tensor(g.observed))


def fit_direct(dev, config, method):
    is_weight = method == "Direct-Weight"
    torch.manual_seed(config["seed"])
    model = DirectNodeModel(dev[0].features.shape[1], config["direct_hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=config["direct_lr"],
                           weight_decay=config["direct_weight_decay"])
    train = []
    for g in dev:
        truth = g.truth.sum(0)
        target = normalized_weights(truth) if is_weight else truth
        train.append((graph_tensor(g), torch.tensor(target, dtype=torch.float32)))
    loss = None
    for _ in range(config["direct_epochs"]):
        opt.zero_grad()
        errors = [(model(*xs, weight=is_weight) - y).abs().mean() for xs, y in train]
        loss = torch.stack(errors).mean()
        loss.backward()
        opt.step()
    model.eval()
    return model, float(loss.detach())


def check_baseline(rows, dataset, out):
    df = pd.DataFrame(rows)
    folder = ROOT / "results/frozen"
    if dataset == "synthetic":
        frozen = pd.read_csv(folder / "synthetic/table1_per_scenario.csv")
        frozen = frozen.rename(columns={"scenario_id": "graph_id", "Method": "method",
                                      "missing_edge_MAE": "edge_mae", "observation_ratio": "ratio"})
        frozen["rep"] = 0
    else:
        frozen = pd.read_csv(folder / "metr_la_topology_disjoint/test_scenario_metrics.csv")
        frozen = frozen.rename(columns={"mask_rep": "rep", "observation_ratio": "ratio",
                                      "E_x2_METR": "E_x", "E_a_all": "edge_mae", "Method": "method"})
    frozen["graph_id"] = frozen.graph_id.astype(str)
    keys = ["graph_id", "rep", "ratio", "method"]
    merged = df.merge(frozen, on=keys, suffixes=("_replay", "_frozen"), validate="one_to_one")
    if len(merged) != len(frozen):
        raise RuntimeError(f"Baseline replay cardinality {len(merged)} vs {len(frozen)}")
    for key in METRICS:
        merged[key + "_abs_delta"] = (merged[key + "_replay"] - merged[key + "_frozen"]).abs()
    save(merged[[*keys, *(k + "_abs_delta" for k in METRICS)]],
         out, dataset + "_baseline_replay")
    print(dataset, "maximum frozen deviations",
          merged[[k + "_abs_delta" for k in METRICS]].max().to_dict(), flush=True)
    return merged


def evaluate_e1_e2(graphs, dataset, config):
    dev = [g for g in graphs if g.split == "development"]
    test = [g for g in graphs if g.split == "test"]
    alpha = 1.0 if dataset == "synthetic" else 100.0
    raw_completions = [g.completed for g in dev]
    asgc = fit_ridge(dev, raw_completions, alpha, residual=True)
    same = fit_ridge(dev, raw_completions, alpha, residual=False)
    if dataset == "synthetic":
        frozen = inputs.npz(inputs.FIXTURES / "frozen_incoming_ridge_model.npz")
        scaler, model = asgc
        np.testing.assert_allclose(scaler.mean_, frozen["mean"], atol=1e-12)
        np.testing.assert_allclose(np.r_[model.intercept_, model.coef_],
                                   frozen["coefficients"], atol=1e-10, rtol=1e-8)

    def low_rank(g):
        return low_rank_completion(g.visible, g.observed, config["low_rank"],
                                   config["low_rank_steps"], config["low_rank_shrinkage"])

    low_cal = fit_ridge(dev, [low_rank(g) for g in dev], alpha, residual=True)
    direct_cfg = dict(config, direct_hidden=config["direct_hidden"][dataset])
    direct = {name: fit_direct(dev, direct_cfg, name)
              for name in ("Direct-Strength", "Direct-Weight")}
    metadata = [{"dataset": dataset, "method": name,
                 "trainable_parameters": sum(p.numel() for p in model.parameters()),
                 "epochs": config["direct_epochs"], "last_pre_update_loss": loss}
                for name, (model, loss) in direct.items()]
    rows = []
    for g in test:
        global_mean, node_mean = mean_completions(g.visible, g.observed)
        lr = low_rank(g)
        strengths = {"GlobalMean": (global_mean.sum(0), global_mean),
                     "NodeMean": (node_mean.sum(0), node_mean),
                     "Raw-GAT": (g.completed.sum(0), g.completed),
                     "ASGC": (infer_ridge(g, g.completed, asgc, True), g.completed),
                     "Direct-Same-Features": (infer_ridge(g, g.completed, same, False), None),
                     "LowRank": (lr.sum(0), lr),
                     "LowRank+ASGC": (infer_ridge(g, lr, low_cal, True), lr)}
        rows.extend(row(g, name, value, completed=edges, dataset=dataset)
                    for name, (value, edges) in strengths.items())
        with torch.no_grad():
            c = direct["Direct-Strength"][0](*graph_tensor(g)).numpy()
            w = direct["Direct-Weight"][0](*graph_tensor(g), weight=True).numpy()
        rows.append(row(g, "Direct-Strength", c, dataset=dataset))
        rows.append(row(g, "Direct-Weight", weights=w, dataset=dataset))
    return rows, metadata


def paired(df, contrasts, config):
    rows = []
    for (dataset, ratio), data in df.groupby(["dataset", "ratio"]):
        for candidate, reference in contrasts:
            for metric in METRICS:
                wide = data.groupby(["graph_id", "method"])[metric].mean().unstack()
                diffs = (wide[candidate] - wide[reference]).dropna().to_numpy()
                n = len(diffs)
                if n < 2:
                    continue
                rng = np.random.default_rng(stable_seed(config["seed"], dataset, ratio,
                                                        candidate, reference, metric))
                sampled = rng.choice(diffs, (config["bootstrap"], n), replace=True).mean(1)
                observed = abs(diffs.mean())
                if n <= 14:
                    signs = np.array(list(itertools.product((-1, 1), repeat=n)))
                    p = float(np.mean(np.abs(signs @ diffs / n) >= observed - 1e-12))
                    test = "exact"
                else:
                    signs = rng.choice([-1, 1], (10000, n))
                    p = (1 + np.sum(np.abs(signs @ diffs / n) >= observed - 1e-12)) / 10001
                    test = "monte_carlo"
                lo, hi = np.quantile(sampled, [0.025, 0.975])
                rows.append(dict(dataset=dataset, ratio=ratio, candidate=candidate,
                                 reference=reference, metric=metric, graphs=n,
                                 mean_difference=diffs.mean(), ci_lo=lo, ci_hi=hi,
                                 sd=diffs.std(ddof=1), median=np.median(diffs),
                                 minimum=diffs.min(), maximum=diffs.max(),
                                 improved=int(np.sum(diffs < 0)), p=p, signflip=test))
    return rows


def e4(out):
    data = pd.read_csv(ROOT / "results/frozen/synthetic/fig3_bound_data.csv")
    raw = data[data.method == "Raw-GAT"].set_index("scenario_id")
    asgc = data[data.method.replace({"GAT+Refinement": "ASGC"}) == "ASGC"].set_index("scenario_id").loc[raw.index]
    result = pd.DataFrame(index=raw.index)
    columns = ["E_c", "E_w", "E_x", "B_w", "B_x", "S_hat", "S_star"]
    for name in columns:
        result[name + "_raw"] = raw[name]
        result[name + "_asgc"] = asgc[name]
        result[name + "_delta"] = asgc[name] - raw[name]
    result["denominator_raw"] = np.maximum(raw.S_hat, raw.S_star)
    result["denominator_asgc"] = np.maximum(asgc.S_hat, asgc.S_star)
    for suffix, source in (("raw", raw), ("asgc", asgc)):
        denominator = result["denominator_" + suffix]
        np.testing.assert_allclose(source.B_w, 2 * source.E_c / denominator, atol=1e-12)
        np.testing.assert_allclose(source.B_x, source.D_X * source.E_c / denominator, atol=1e-12)
    tolerance = 1e-12
    result["E_c_decreases"] = result["E_c_delta"] < -tolerance
    summary = []
    for bound, error in (("B_w", "E_w"), ("B_x", "E_x")):
        b = result[bound + "_delta"] < -tolerance
        e = result[error + "_delta"] < -tolerance
        result[bound + "_tightens"] = b
        result[error + "_decreases"] = e
        result[bound + "_discordant"] = b != e
        summary.append(dict(bound=bound, error=error, scenarios=len(b), tighter=b.sum(),
                            error_lower=e.sum(), both=(b & e).sum(),
                            bound_only=(b & ~e).sum(), error_only=(~b & e).sum(),
                            neither=(~b & ~e).sum(),
                            mean_bound_delta=result[bound + "_delta"].mean(),
                            mean_error_delta=result[error + "_delta"].mean()))
    save(result.reset_index(), out, "e4_bound_scenarios")
    save(summary, out, "e4_bound_summary")


def e3(out, config):
    inputs.legacy_generator()
    metr.GAT_CFG["input_dim"] = 24
    metr.GAT_CFG["max_epochs"] = config["scale_gat_epochs"]
    rows = []
    for n in config["scale_nodes"]:
        conditions = list(itertools.product(inputs.PROFILES,
                                            range(config["scale_replicates_per_profile"]),
                                            config["ratios"]))
        dev = [inputs.scale_graph(n, "development", profile, rep, config["seed"], ratio)
               for profile, rep, ratio in conditions]
        fitted = fit_ridge(dev, [g.completed for g in dev], 1.0, residual=True)
        for profile, rep, ratio in conditions:
            flow_start = perf_counter()
            g = inputs.scale_graph(n, "test", profile, rep, config["seed"], ratio)
            corrected = infer_ridge(g, g.completed, fitted, True)
            output = row(g, "ASGC", corrected, completed=g.completed,
                         dataset="synthetic-scale")
            flow_seconds = perf_counter() - flow_start
            for _ in range(config["scale_timing_warmup"]):
                infer_ridge(g, g.completed, fitted, True)
            timings = []
            for _ in range(config["scale_timing_repetitions"]):
                start = perf_counter()
                infer_ridge(g, g.completed, fitted, True)
                timings.append(perf_counter() - start)
            tracemalloc.start()
            features(g, g.completed)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            common = dict(candidates=n * (n - 1), profile=profile, gat_seconds=g.gat_seconds,
                          graph_sha256=array_hash(g.truth))
            rows.append(dict(output, **common,
                             calibration_seconds=np.median(timings),
                             full_seconds=flow_seconds,
                             feature_traced_peak_bytes=peak))
            rows.append(dict(row(g, "Raw-GAT", g.completed.sum(0), completed=g.completed,
                                 dataset="synthetic-scale"), **common))
        print(f"E3 completed N={n}", flush=True)
        save(rows, out, "e3_scale_scenarios")
    cols = [*METRICS, "gat_seconds", "calibration_seconds", "full_seconds",
            "feature_traced_peak_bytes"]
    save(pd.DataFrame(rows).groupby(["nodes", "candidates", "ratio", "method"],
                                    as_index=False)[cols].mean(), out, "e3_scale_summary")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["aggregate", "synthetic", "metr", "scale", "bounds"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rebuttal.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "results/rebuttal"):
        raise ValueError("Output must be below results/rebuttal")
    out.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.smoke:
        cfg["direct_epochs"] = 2
        cfg["scale_nodes"] = [10]
        cfg["scale_gat_epochs"] = 2
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    (out / "run.json").write_text(json.dumps({
        "argv": [Path(sys.argv[0]).name, args.experiment, "--out", str(out.relative_to(ROOT))] + (["--smoke"] if args.smoke else []), "config": cfg, "config_sha256": sha256_file(args.config),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }, indent=2), encoding="utf-8")
    if args.experiment == "aggregate":
        audit_aggregate(out)
    elif args.experiment == "scale":
        e3(out, cfg)
    elif args.experiment == "bounds":
        e4(out)
    else:
        dataset = "synthetic" if args.experiment == "synthetic" else "METR-LA"
        if dataset == "synthetic":
            graphs = inputs.synthetic()
            if args.smoke:
                tests = [g for g in graphs if g.split == "test"]
                graphs = [g for g in graphs if g.split == "development"] + [
                    g for ratio in cfg["ratios"] for g in
                    [s for s in tests if s.ratio == ratio][:2]
                ]
        else:
            graphs = list(inputs.metr_graphs(out, args.smoke))
        save([dict(dataset=dataset, graph_id=g.graph_id, rep=g.rep, ratio=g.ratio,
                   split=g.split, mask_sha256=array_hash(g.observed),
                   graph_sha256=array_hash(g.truth), observed=int(g.observed.sum()))
              for g in graphs], out, "graph_manifest")
        rows, model_metadata = evaluate_e1_e2(graphs, dataset, cfg)
        raw = pd.DataFrame(rows)
        for experiment in ("e1", "e2"):
            is_low_rank = raw.method.str.startswith("LowRank")
            df = raw[is_low_rank if experiment == "e2" else ~is_low_rank]
            summary = df.groupby(["dataset", "ratio", "method"], as_index=False)[list(METRICS)]
            save(df, out, experiment + "_scenarios")
            save(summary.mean(), out, experiment + "_summary")
            save(summary.std(), out, experiment + "_sd")
            contrasts = [("LowRank+ASGC", "LowRank")] if experiment == "e2" else [
                ("ASGC", name) for name in df.method.unique() if name != "ASGC"]
            save(paired(df, contrasts, cfg), out, experiment + "_paired")
        save(model_metadata, out, "model_parameters")
        if not args.smoke:
            check_baseline(rows, dataset, out)


if __name__ == "__main__":
    main()
