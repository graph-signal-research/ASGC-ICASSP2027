"""Read the original synthetic artifacts and reconstruct the METR-LA inputs."""
from dataclasses import dataclass
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np

from scripts import run_metr_la_topology_disjoint as metr
from src.utils import stable_seed

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data/rebuttal_synthetic"
METR_DATA = Path(os.environ.get("ASGC_METR_DATA", ROOT / "data/METR-LA"))
PROFILES = ("baseline", "two_camp_moderate", "two_camp_severe",
            "minority_outlier", "three_camp")


@dataclass
class Graph:
    graph_id: str
    ratio: float
    rep: int
    split: str
    truth: np.ndarray
    observed: np.ndarray
    features: np.ndarray
    signals: np.ndarray
    completed: np.ndarray
    gat_seconds: float = float("nan")

    @property
    def visible(self):
        return np.where(self.observed, self.truth, 0.0)

    @property
    def key(self):
        return self.graph_id, self.rep, self.ratio


def npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def fixture(name):
    data = npz(FIXTURES / name)
    return data, [
        Graph(str(gid), float(data["ratio"][i]), int(data["rep"][i]),
              str(data["split"][i]), data["truth"][i], data["observed"][i],
              data["features"][i], data["signals"][i], data["completed"][i])
        for i, gid in enumerate(data["graph_id"])
    ]


def synthetic():
    return fixture("table1_inputs.npz")[1]


def legacy_generator():
    path = os.environ.get("ASGC_LEGACY_GDM")
    if not path or not (Path(path) / "src/gdm/simulation.py").is_file():
        raise RuntimeError("For E3 timing only, set ASGC_LEGACY_GDM to the archived "
                           "GDM_Experimental_Code_V1.2.5-B-R1_Clean_V4 checkout")
    src = str(Path(path).resolve() / "src")
    if src not in sys.path:
        sys.path.insert(0, src)

def graph_gat(truth, features, seed, ratio):
    observed, fit, validation, _ = metr.make_candidate_masks(
        len(truth), seed, ratio, metr.INTERNAL_VALIDATION_FRACTION
    )
    visible = np.where(observed, truth, np.nan)
    start = perf_counter()
    model, record = metr.train_gat_candidate(features, visible, fit, validation, seed, ratio)
    completed = metr.predict_completed_candidate(model, features, visible, observed)
    return observed, completed, perf_counter() - start, record


def check_metr_data():
    required = ("metr-la.h5", "adj_mx.pkl", "graph_sensor_locations.csv")
    missing = [name for name in required if not (METR_DATA / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)}. See docs/DATA.md or set ASGC_METR_DATA."
        )


def metr_graphs(out, smoke):
    check_metr_data()
    data = METR_DATA
    groups, _, _ = metr.location_only_groups(data)
    sensor_ids, _, adjacency = metr.load_metr_la_graph(data)
    prefix, temporal = metr.read_development_prefix(data, sensor_ids, 0.70, 0.80)
    graphs = metr.prepare_graph_data(groups, sensor_ids, adjacency, prefix,
                                     temporal["train_stop_index_exclusive"])
    plan = [(split, gid, rep, ratio)
            for split, ids in (("development", metr.DEV_GROUPS), ("test", metr.TEST_GROUPS))
            for gid in (ids[:2] if smoke else ids)
            for rep in ([0] if smoke else metr.MASK_REPS)
            for ratio in metr.OBS_RATIOS]
    for split, gid, rep, ratio in plan:
        g = graphs[gid]
        tag = f"{gid}_{rep}_{round(ratio * 100)}"
        cache = out / f"gat_{tag}.npz"
        seed = metr.graph_mask_seed(gid, rep)
        reference_cache = ROOT / "results/rebuttal/metr" / cache.name
        if not cache.exists() and reference_cache.exists():
            cache = reference_cache
        if cache.exists():
            d = npz(cache)
            observed, completed, seconds = d["observed"], d["completed"], float(d["seconds"])
            expected, _, _, _ = metr.make_candidate_masks(
                20, seed, ratio, metr.INTERNAL_VALIDATION_FRACTION
            )
            if not np.array_equal(expected, observed):
                raise RuntimeError(f"Invalid cache mask for {tag}")
            completed[observed] = g["truth"][observed]
            np.fill_diagonal(completed, 0.0)
        else:
            observed, completed, seconds, record = graph_gat(
                g["truth"], g["node_features"], seed, ratio
            )
            np.savez_compressed(cache, observed=observed, completed=completed, seconds=seconds,
                                training_record=str(record))
            print(f"METR-LA {split} {tag} GAT {seconds:.2f}s", flush=True)
        yield Graph(str(gid), ratio, rep, split, g["truth"], observed,
                    g["node_features"], g["windows"], completed, seconds)


def scale_graph(n, split, profile, replicate, seed, ratio):
    """Generate a same-size controlled graph with the original GDM simulators."""
    legacy_generator()
    from dataclasses import replace
    from gdm.experiments.p3_training_protocol import _stage1_opinions
    from gdm.experiments.controlled_scenario_library import (
        _apply_opinion_structure, load_controlled_scenario_library_config,
    )
    from gdm.simulation import (
        generate_controlled_assessment_scenarios, generate_directed_trust_scenario,

    )

    protocol = load_controlled_scenario_library_config(
        FIXTURES / "scale_generator.yaml"
    )
    project = replace(protocol.project, expert_count=n,
                      expert_labels=tuple(f"DM{i+1:02d}" for i in range(n)))
    key = (seed, n, split, profile, replicate)
    assessment_seed = stable_seed(*key, "assessment")
    graph_seed = stable_seed(*key, "truth")
    mask_seed = stable_seed(*key, "edges")
    profile_seed = stable_seed(*key, "profile")

    missing_rate = (0.1, 0.3)[(PROFILES.index(profile) + replicate) % 2]
    assessment = generate_controlled_assessment_scenarios(project, replace(
        protocol.assessment_base, scenario_count=1, seed=assessment_seed,
        expert_bias_std=0.15, noise_std=0.08, missing_rate=missing_rate
    ))
    truth = generate_directed_trust_scenario(project, replace(
        protocol.trust_base, truth_seed=graph_seed, observation_seed=mask_seed,
        observed_edge_ratio=ratio
    )).truth
    complete, _ = _apply_opinion_structure(assessment.complete_assessments[0],
                                            project, protocol.opinion_structures[profile],
                                            profile_seed)
    signal_mask = assessment.observed_mask[0]

    signals = _stage1_opinions(np.where(signal_mask, complete, np.nan),
                                  signal_mask, project.criteria)
    x = signals.reshape(n, -1)
    observed, completed, seconds, _ = graph_gat(truth, x, mask_seed, ratio)
    return Graph(f"{split}-{profile}-{replicate}", ratio, replicate, split, truth, observed,
                 x, signals, completed, seconds)
