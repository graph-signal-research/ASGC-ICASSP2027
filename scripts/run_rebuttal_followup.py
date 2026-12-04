"""Run predeclared E5–E9 using the stage-two caches."""
import argparse
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import rebuttal_inputs as inputs
from scripts.run_rebuttal import (ROOT, features, fit_direct, fit_ridge, graph_tensor,
                                 infer_ridge, paired, row, save)
from src.models.asgc import normalized_weights
from src.models.rebuttal import mean_completions
from src.utils import array_hash, stable_seed


def split(graphs):
    return ([g for g in graphs if g.split == "development"],
            [g for g in graphs if g.split == "test"])


def folds(dev):
    ids = sorted({g.graph_id for g in dev})
    groups = np.array_split(ids, min(4, len(ids)))
    for held in groups:
        yield ([g for g in dev if g.graph_id not in held],
               [g for g in dev if g.graph_id in held])


def visible_features(g):
    v = g.visible
    return np.column_stack([g.features, v.sum(0), v.sum(1),
                            g.observed.sum(0), g.observed.sum(1)])


def regression(dev):
    return make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(
        np.vstack([visible_features(g) for g in dev]),
        np.concatenate([g.truth.sum(0) for g in dev]))


def predict(g, model, method, dataset):
    if method == "Visible-Ridge":
        lower = g.visible.sum(0)
        c = np.clip(model.predict(visible_features(g)), lower,
                    lower + len(g.truth) - 1 - g.observed.sum(0))
        return row(g, method, c, dataset=dataset)
    weight = method == "Direct-Weight"
    with torch.no_grad():
        output = model(*graph_tensor(g), weight=weight).numpy()
    return row(g, method, weights=output, dataset=dataset) if weight else row(
        g, method, output, dataset=dataset)


def train_family(dev, test, dataset, cfg):
    methods = ["Direct-Strength", "Direct-Weight"]
    rows, cv, budget = [], [], []
    best = {}
    for method in methods:
        for i, settings in enumerate(cfg["search"][dataset]):
            for fold, (train, val) in enumerate(folds(dev)):
                for seed in cfg["initializations"]:
                    model, _ = fit_direct(train, dict(cfg, **settings, seed=seed), method)
                    scores = pd.DataFrame([predict(g, model, method, dataset) for g in val])
                    for gid, value in scores.groupby("graph_id").E_w.mean().items():
                        cv.append(dict(dataset=dataset, method=method, candidate=i,
                                       fold=fold, graph_id=gid, seed=seed, E_w=value))
        means = pd.DataFrame(cv).query("method == @method").groupby("candidate").E_w.mean()
        choice = int(means.idxmin())
        settings = cfg["search"][dataset][choice]
        best[method] = settings
        for seed in cfg["initializations"]:
            t = perf_counter()
            model, loss = fit_direct(dev, dict(cfg, **settings, seed=seed), method)
            budget.append(dict(dataset=dataset, method=method, seed=seed, candidate=choice,
                               parameters=sum(p.numel() for p in model.parameters()),
                               seconds=perf_counter()-t, train_loss=loss, **settings))
            rows.extend(dict(predict(g, model, method, dataset), seed=seed) for g in test)
    model = regression(dev)
    budget.append(dict(dataset=dataset, method="Visible-Ridge",
                       parameters=model[-1].coef_.size + 1))
    rows.extend(dict(predict(g, model, "Visible-Ridge", dataset), seed=-1) for g in test)
    return rows, cv, budget, best


def summary(df, keys):
    # Only distinct test graphs contribute to inferential sample size and SD.
    columns = ["E_c", "E_w", "E_x", "edge_mae"]
    graph = df.groupby([*keys, "graph_id"], as_index=False)[columns].mean()
    return graph.groupby(keys)[columns].agg(["mean", "std"]).pipe(
        lambda x: x.set_axis(["_".join(c) for c in x.columns], axis=1)).reset_index()


def evaluated(g, name, c, dataset):
    return row(g, name, c, completed=g.completed, dataset=dataset)


def e6_e7(graphs, dataset, cfg, out):
    dev, test = split(graphs)
    ids = sorted({g.graph_id for g in dev})
    assert not {array_hash(g.truth) for g in dev}.intersection(array_hash(g.truth) for g in test)
    alpha = 1 if dataset == "synthetic" else 100
    e6, samples, e7 = [], [], []
    for fraction in (0.25, 0.50, 0.75, 1.0):
        count = round(fraction * len(ids))
        draw_seed = stable_seed(cfg["seed"], dataset, fraction)
        rng = np.random.default_rng(draw_seed)
        if math.comb(len(ids), count) <= cfg["subsamples"]:
            subsets = list(itertools.combinations(ids, count))
        else:
            subsets = []
            while len(subsets) < cfg["subsamples"]:
                sample = tuple(sorted(rng.choice(ids, count, replace=False)))
                if sample not in subsets:
                    subsets.append(sample)
        for rep, selected in enumerate(subsets):
            seed = draw_seed
            sub = [g for g in dev if g.graph_id in selected]
            model = fit_ridge(sub, [g.completed for g in sub], alpha, True)
            samples.append(dict(dataset=dataset, fraction=fraction, draw=rep, seed=seed,
                                development_graphs=len(selected), development_scenarios=len(sub),
                                graph_ids=" ".join(selected)))
            for g in test:
                c = infer_ridge(g, g.completed, model, True)
                e6.append(dict(evaluated(g, "ASGC", c, dataset), fraction=fraction, draw=rep))
    for i, name in enumerate(("GlobalMean", "NodeMean")):
        def complete(g):
            return mean_completions(g.visible, g.observed)[i]
        model = fit_ridge(dev, [complete(g) for g in dev], alpha, True)
        for g in test:
            c = complete(g)
            e7.append(row(g, name, c.sum(0), completed=c, dataset=dataset))
            e7.append(row(g, name+"+ASGC", infer_ridge(g, c, model, True),
                          completed=c, dataset=dataset))
    parent = ROOT / "results/rebuttal" / ("synthetic" if dataset == "synthetic" else "metr")
    historical = pd.concat([pd.read_csv(parent / "e1_scenarios.csv").query(
        'method in ["ASGC", "Raw-GAT"]'), pd.read_csv(parent / "e2_scenarios.csv")])
    historical["graph_id"] = historical.graph_id.astype(str)
    e7 = pd.concat([pd.DataFrame(e7).assign(provenance="E7"),
                    historical.assign(provenance="E1/E2 reused")])
    e6 = pd.DataFrame(e6)
    e6_draw = e6.groupby(["dataset", "fraction", "ratio", "draw"])[["E_w", "E_x"]].mean()
    e6_rollup = e6_draw.groupby(level=[0, 1, 2]).agg(["mean", "std"])
    e6_rollup.columns = ["_".join(c) for c in e6_rollup.columns]
    for name, data in {
        "e6_scenarios": e6, "e6_draws": e6_draw.reset_index(),
        "e6_summary": e6_rollup.reset_index(), "e6_samples": samples,
        "e7_scenarios": e7, "e7_summary": summary(e7, ["dataset", "ratio", "method"]),
        "e7_paired": paired(e7, [("GlobalMean+ASGC", "GlobalMean"),
                                  ("NodeMean+ASGC", "NodeMean"), ("ASGC", "Raw-GAT"),
                                  ("LowRank+ASGC", "LowRank")], cfg),
    }.items():
        save(data, out, name)


def e9_cv(dev, dataset, cfg, out):
    e9 = []
    for index, (train, val) in enumerate(folds(dev)):
        for strength in cfg["alphas"]:
            model = fit_ridge(train, [g.completed for g in train], strength, True)
            for g in val:
                c = infer_ridge(g, g.completed, model, True)
                e9.append(dict(evaluated(g, "ASGC", c, dataset), fold=index, alpha=strength))
    save(e9, out, 'e9_cv')
    save(summary(pd.DataFrame(e9), ['dataset', 'alpha']), out, 'e9_summary')


def structured_test():
    data, graphs = inputs.fixture("structured_inputs.npz")
    return zip(data["mechanism"], graphs)


def structured_masks(truth, graph_id, mechanism):
    """Use the original Fig. 5 weighted deletion order with an isolated ID."""
    import hashlib

    def seed(namespace):
        parts = [202609080701, graph_id, *namespace]
        digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
        return int.from_bytes(digest[:8], "big") % (2**32 - 1)

    n = len(truth)
    pairs = np.argwhere(~np.eye(n, dtype=bool))
    if mechanism == "Target-biased":
        weights = (truth.sum(0) + 1e-8)[pairs[:, 1]]
    elif mechanism == "Block":
        targets = np.random.default_rng(seed(["block-targets"])).choice(n, 3, replace=False)
        weights = np.where(np.isin(pairs[:, 1], targets), 4.0, 1.0)
    else:
        raise ValueError(mechanism)
    u = np.maximum(np.random.default_rng(seed([mechanism, "deletion-order"])).random(len(pairs)),
                   1e-15)
    order = np.argsort(-np.log(u) / weights)
    result = {}
    for ratio in (0.4, 0.55, 0.7):
        mask = ~np.eye(n, dtype=bool)
        removed = pairs[order[:len(pairs) - round(ratio * len(pairs))]]
        mask[removed[:, 0], removed[:, 1]] = False
        result[ratio] = mask
    return result


def structured_dev(dev, mechanism, cfg):
    for g in dev:
        if mechanism == "Uniform":
            seed = stable_seed(cfg["seed"], "e8-uniform", g.graph_id)
            n = len(g.truth)
            pairs = np.argwhere(~np.eye(n, dtype=bool))
            order = np.random.default_rng(seed).permutation(len(pairs))
            masks = {}
            for ratio in (0.4, 0.55, 0.7):
                mask = np.zeros_like(g.observed)
                visible = pairs[order[:round(ratio * len(pairs))]]
                mask[visible[:, 0], visible[:, 1]] = True
                masks[ratio] = mask
        else:
            masks = structured_masks(g.truth, "E8-dev-" + g.graph_id, mechanism)
        for ratio, mask in masks.items():
            # Direct models never receive a completed matrix.
            yield replace(g, ratio=ratio, observed=mask, completed=np.zeros_like(g.truth))


def e8(dev, cfg, chosen, out):
    asgc = fit_ridge(dev, [g.completed for g in dev], 1, True)
    test = list(structured_test())
    if {array_hash(g.truth) for g in dev}.intersection(array_hash(g.truth) for _, g in test):
        raise ValueError("Structured test shares development truth")
    uniform_models = {}
    for method, settings in chosen.items():
        uniform_dev = list(structured_dev(dev, "Uniform", cfg))
        for seed in cfg["initializations"]:
            uniform_models[method, seed] = fit_direct(
                uniform_dev, dict(cfg, **settings, seed=seed), method)[0]
    rows, manifest = [], []
    for mechanism in ("Uniform", "Target-biased", "Block"):
        scenarios = [g for m, g in test if m == mechanism]
        for g in scenarios:
            manifest.append(dict(mechanism=mechanism, graph_id=g.graph_id, ratio=g.ratio,
                                 mask_sha256=array_hash(g.observed), observed=int(g.observed.sum())))
            for method, c in [("Raw-GAT", g.completed.sum(0)),
                              ("ASGC", infer_ridge(g, g.completed, asgc, True))]:
                rows.append(dict(evaluated(g, method, c, "synthetic"), mechanism=mechanism,
                                 training="paper-frozen", seed=-1))
        for training in ("uniform-transfer", "matched-mechanism"):
            train = list(structured_dev(dev, mechanism if training == "matched-mechanism"
                                      else "Uniform", cfg))
            for method, settings in chosen.items():
                for seed in cfg["initializations"]:
                    if training == "uniform-transfer" or mechanism == "Uniform":
                        model = uniform_models[method, seed]
                    else:
                        model, _ = fit_direct(train, dict(cfg, **settings, seed=seed), method)
                    rows.extend(dict(predict(g, model, method, "synthetic"), mechanism=mechanism,
                                     training=training, seed=seed) for g in scenarios)
    df = pd.DataFrame(rows)
    stats = []
    for mechanism, group in df.groupby("mechanism"):
        for regime in ("uniform-transfer", "matched-mechanism"):
            subset = group[group.training.isin([regime, "paper-frozen"])]
            stats.extend(dict(r, mechanism=mechanism, training=regime) for r in paired(
                subset, [("ASGC", m) for m in ("Raw-GAT", "Direct-Strength", "Direct-Weight")], cfg))
    save(manifest, out, "e8_masks")
    save(df, out, "e8_scenarios")
    save(summary(df, ["mechanism", "ratio", "training", "method"]), out, "e8_summary")
    save(stats, out, "e8_paired")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dataset", choices=("all", "synthetic", "metr"), default="all")
    parser.add_argument("--check-inputs", action="store_true",
                        help="Validate input availability without fitting or writing results.")
    args = parser.parse_args()
    if not args.check_inputs and args.out is None:
        parser.error("--out is required unless --check-inputs is set")
    datasets = {}
    if args.dataset in ("all", "synthetic"):
        datasets["synthetic"] = inputs.synthetic()
    if args.check_inputs:
        if "synthetic" in datasets:
            structured = list(structured_test())
            if len(datasets["synthetic"]) != 40 or len(structured) != 180:
                raise ValueError("Unexpected synthetic input counts")
            print("Synthetic inputs: 40 base scenarios and 180 structured scenarios")
        if args.dataset in ("all", "metr"):
            inputs.check_metr_data()
            print("METR-LA input files present")
        return
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "results/rebuttal"):
        parser.error("Output must be below results/rebuttal")
    out.mkdir(parents=True, exist_ok=False)
    cfgpath = ROOT / "configs/rebuttal_followup.yaml"
    cfg = yaml.safe_load(cfgpath.read_text(encoding="utf-8"))
    shutil.copyfile(cfgpath, out / cfgpath.name)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.dataset in ("all", "metr"):
        datasets["METR-LA"] = list(inputs.metr_graphs(out, False))
    selected = {}
    for dataset, graphs in datasets.items():
        p = out / dataset
        p.mkdir(exist_ok=True)
        dev, test = split(graphs)
        results, cv, budget, selected[dataset] = train_family(dev, test, dataset, cfg)
        frame = pd.DataFrame(results)
        old_root = ROOT / "results/rebuttal" / ("synthetic" if dataset == "synthetic" else "metr")
        prior = pd.read_csv(old_root / "e1_scenarios.csv").query('method in ["Raw-GAT", "ASGC"]')
        prior["graph_id"] = prior.graph_id.astype(str)
        combined = pd.concat([frame, prior.assign(seed=-1)])
        save(combined, p, "e5_scenarios")
        save(cv, p, "e5_cv")
        save(budget, p, "e5_budget")
        save(summary(combined, ["dataset", "ratio", "method"]), p, "e5_summary")
        save(frame.groupby(["dataset", "ratio", "method", "seed"],
                           as_index=False)[["E_c", "E_w", "E_x"]].mean(), p, "e5_seed_means")
        save(paired(combined, [("ASGC", m) for m in ("Raw-GAT", "Direct-Strength",
                     "Direct-Weight", "Visible-Ridge")], cfg), p, "e5_paired")
        means = pd.read_csv(p / "e5_seed_means.csv")
        seed_sd = means.groupby(["dataset", "ratio", "method"], as_index=False)[
            ["E_c", "E_w", "E_x"]].std()
        save(seed_sd, p, "e5_seed_sd")
        print(f"{dataset} E5 finished", flush=True)
        e6_e7(graphs, dataset, cfg, p)
        print(f"{dataset} E6/E7 finished", flush=True)
    (out / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    if "synthetic" in datasets:
        e8(split(datasets["synthetic"])[0], cfg, selected["synthetic"], out)
        print("E8 finished", flush=True)
    for dataset, graphs in datasets.items():
        e9_cv(split(graphs)[0], dataset, cfg, out / dataset)
    print("E9 finished", flush=True)


if __name__ == "__main__":
    main()
