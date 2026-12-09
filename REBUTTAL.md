# Response to Reviewers and Supplementary Experiments

*Aggregation-Aware Strength-Guided Calibration for Information Fusion over Incomplete Directed Graphs*

## Author response

We thank the reviewers. We clarify misunderstandings using evidence already in the manuscript, with extensive supplementary experiments and analyses corroborating its conclusions. Tables S1–S10 summarize this evidence (E1–E9 and the feature ablation). Detailed experimental protocols, full metrics, and statistical comparisons are provided in [Tables A1–A21](REBUTTAL_EXPERIMENTS.md).

### Response to Reviewer 3B7A

#### Fusion fidelity

**Edge recovery and fusion accuracy are distinct objectives under incomplete graph observations.** Section 1 and Fig. 1 explain why: incoming edge errors may accumulate or cancel before normalization. Table 1 illustrates this distinction: NodeMean has a lower edge MAE than Raw-GAT (0.1493 versus 0.1531), but a higher fused signal error (0.0055 versus 0.0050). The discrepancy motivates ASGC's calibration of the node in-strengths that determine normalized fusion weights, with the completed adjacency retained for edge-level applications.

#### Theoretical justification

**Proposition 1 identifies node in-strengths as a sufficient structural representation for normalized fusion in Eq. (2).** Graphs with identical in-strength vectors yield identical fusion weights and, for fixed node signals, identical fused signals. This identifies aggregation-invariant edge perturbations and explains why edge-level reconstruction accuracy alone does not determine fusion fidelity. Eqs. (7)–(8) bound weight and fused signal deviations via in-strength errors, providing the theoretical basis for targeted calibration of this fusion-relevant structural quantity. With the completed adjacency unchanged, the original experiments report mean fused signal error reductions of 14.4% on synthetic graphs and 29.7%–40.5% on METR-LA relative to Raw-GAT (Tables 1–2).

E4 reanalyzes the theoretical bounds and realized errors in the 20 original synthetic scenarios. In Table S4, the weight-error bound and actual weight error decrease together in 16 scenarios. The fused signal bound and actual error each decrease in 16 scenarios, including 13 joint decreases. The bounds quantify worst-case error propagation; realized fusion errors also depend on the node signals and their alignment with weight errors. This paired analysis provides empirical evidence of the fusion improvements alongside the deterministic error bounds.

#### Notation and complexity

Section 3.3 already explains the eight statistics after Eq. (9): preliminary in-strength, the observed and predicted missing incoming weight sums, their edge counts and means, and the dispersion of predicted missing weights. It also defines z<sub>i</sub> before Eq. (10) using centering and scaling statistics fitted on the development set. We will explicitly define D<sub>dev</sub> as the development graph set and V<sub>g</sub> as the node set of graph g in Eq. (10).

**Calibration requires O(E+N) time because the incoming candidate sets are disjoint.** As analyzed after Algorithm 1, the loop in Lines 2–7 partitions the candidate edges by target node: each candidate edge is visited once across all target nodes. The eight statistics require O(E) operations in total, where E includes all candidate edges, including missing ones. Standardization, residual prediction, projection, and normalization require O(N) operations. Target-wise streaming accumulation uses O(N) auxiliary state, whereas the current dense implementation uses O(N<sup>2</sup>) auxiliary space. The separate fusion stage costs O(NMP).

#### Experimental clarification

Section 4.1 already defines the baselines and specifies deterministic signal imputation before feature construction. Raw-GAT is the first-stage graph estimate. GlobalMean fills missing edges with the observed global mean; NodeMean uses the target's observed incoming mean, with GlobalMean as a fallback when the target has no observed incoming weights. Signal imputation handles missing node-signal entries as input preprocessing, while graph completion estimates the missing edges in the problem formulation of Section 2.1. The five original signal-heterogeneity profiles—baseline, moderate and severe balanced two-camp, minority-outlier, and three-camp—are detailed in the supplementary material below.

The original AggregateBasic ablation uses four statistics: the observed and predicted missing incoming weight sums and their respective edge counts, with graph-wide projection. Its description in the manuscript lists three statistics. We correct the description in the supplement and will revise it in the final manuscript; the submitted ASGC method and original experimental values remain unchanged.

**Under a common node-wise feasible projection, the full eight-feature representation achieves the lowest mean weight and fused signal errors among the tested sets (Table S10).** This comparison isolates the effect of the feature set under a shared projection and provides empirical support for the original eight-feature design.

### Response to Reviewer 4F1D

#### Direct prediction and calibration

ASGC refines fusion-relevant quantities through incoming-edge statistics while retaining the completed adjacency for edge-level applications. E5 compares this two-stage design with direct-strength and direct-weight GNNs using shared complete reference development graphs and held-out test inputs. Direct GNN hyperparameters are selected through graph-grouped development validation, and test results are averaged over three random initializations.

**Relative to the evaluated direct GNNs, ASGC reduces mean fused signal error by 25.6%–65.7% across the four dataset–observation-ratio settings (Table S5).** Seven of eight graph-level paired 95% confidence intervals favor ASGC and exclude zero. These comparisons quantify the empirical advantages of structural calibration under the evaluated architectures and training protocols. Tables A7–A9 and A15–A17 report the training configurations and parameter counts.

#### Structural representation

**E1 supports the use of the eight-feature representation in both residual and absolute in-strength regression.** The two formulations use the same features, development split, regularization, and projection. Absolute regression gives slightly lower mean fused signal errors in all four settings, with all four paired confidence intervals including zero. Table S10 complements this comparison by varying the feature set under a common node-wise projection. Together, these results support the eight-feature design across the evaluated regression formulations.

#### Evaluation objective and interpretation

**Sections 2.1–2.2 define fidelity to the fused signal of the complete reference graph under the specified normalized weighting rule as the evaluation objective.** Eqs. (7)–(8) characterize deterministic error propagation, while the paired analysis in Table S4 reports realized errors separately. The original and supplementary experiments assess complete-graph fusion fidelity across the evaluated graph sizes, reference-data quantities, and missingness patterns. External forecasting or estimation tasks require separately defined objectives and evaluation protocols.

#### Scalability

**ASGC reduces mean fusion error by 49.3%–56.1% relative to Raw-GAT on the evaluated 80-node synthetic graphs, with an average calibration time of approximately 2.63 ms.** E3 complements the complexity analysis following Algorithm 1 by evaluating 10-, 20-, 40-, and 80-node synthetic graphs, using independent development and test graphs at each size. Table S3 reports lower mean fused signal error in seven of eight settings, including both observation ratios at 20, 40, and 80 nodes. Timings are measured on a single-threaded CPU and cover calibration alone; GAT training and graph completion are separate stages. These results characterize scalability within the evaluated synthetic graph family.

#### Reference data and generalization

**With one complete METR-LA development graph, calibration reduces mean fused signal error by 28.0%–37.8% relative to Raw-GAT (Table S6).** These reductions are averaged over all four single-graph subsets at the two observation ratios, under the representative-development-graph assumption in Section 3.3. The test graphs remain fixed and sensor-disjoint from the development graphs.

E8 evaluates transfer across three missingness patterns, while E9 examines the sensitivity of fusion-weight estimation to the ridge penalty on development graphs. Together with E6, they characterize how calibration performance varies with reference-data availability, observation patterns, and regularization. The corresponding protocols and results are presented below.

### Response to AC16

#### Scope and scientific significance

**ASGC addresses a graph signal processing problem: how graph reconstruction errors propagate through normalized fusion.** Section 1 and Refs. [22]–[26] motivate the study of graph estimation in relation to downstream objectives. Refs. [1]–[3] connect the problem to graph signal processing, and Refs. [6]–[21] to graph recovery and estimation. Proposition 1 and Eqs. (7)–(8) link the structural representation governing the specified fusion operator to its error propagation, providing the basis for target-wise calibration. This focus on the fusion operator and its sensitivity to graph estimation errors aligns with Signal Processing Theory and Methods (SPTM).

#### Applicability across completion methods

**The calibration principle extends across four completion methods, reducing mean fused signal error in 14 of 16 settings (Table S7).** In addition to the direct-strength and direct-weight GNN comparisons in E5, E2 and E7 evaluate calibration with GAT, low-rank completion, NodeMean, and GlobalMean. Under the specified normalization, fusion weights depend on calibrated in-strengths. A calibrator is learned from the corresponding development completions for each estimator, with its completed adjacency preserved. These comparisons demonstrate the applicability of strength-guided calibration across the evaluated completion methods.

#### AI disclosure

We will disclose AI assistance in the final manuscript, specifying the tools, purposes, and extent of use in accordance with the applicable disclosure requirements.

### Review complaint

Reviewer 3B7A acknowledges moderate novelty and minor, correctable technical issues, yet assigns disproportionately low scores. Several comments overlook existing explanations, suggesting the manuscript was not carefully reviewed. We strongly suspect LLM authorship. We ask the AC to downweight or disregard this review.

### Conclusion

ASGC establishes a theoretical link between graph estimation and signal fusion, offering a new perspective on information fusion under incomplete observations, relevant to graph signal processing and networked sensing at ICASSP.

## Supplementary experiments

E1–E9 and the feature ablation address the structural representation, error propagation, reference-data requirements, and applicability across graph sizes, estimators, and observation patterns. E4 reanalyzes the original scenarios; the other studies examine the existing design under the requested comparisons and evaluation conditions. Tables S1–S10 summarize the results; [Tables A1–A21](REBUTTAL_EXPERIMENTS.md) give the detailed protocols and metrics.

E1, E2, and E5–E7 use 20 synthetic development graphs and 20 independent test graphs, with ten test graphs per observation ratio. METR-LA comprises four development and six test graphs with disjoint sensor sets. Each graph contains 20 sensors and is evaluated using two observation masks per ratio.

Complete reference labels used for calibration and direct prediction are restricted to development graphs. Graph-specific GAT estimation uses observed test edges for training and validation.

The evaluation metrics are in-strength error (E<sub>c</sub>), normalized weight error (E<sub>w</sub>), fused signal error (E<sub>x</sub>), and MAE over unobserved edges. All supplementary METR-LA comparisons use graph estimates obtained under a common protocol; the original results are retained. For tables spanning both datasets, fused-signal error means E<sub>x</sub> for synthetic graphs and E<sub>x,2</sub><sup>METR</sup>, the mean per-window temporal ℓ<sub>2</sub> deviation, for METR-LA. Bold and underline mark the lowest and second-lowest distinct errors within each comparable setting. Exact ties share a rank. Groups without a distinct comparison are left unmarked. Rank formatting is descriptive and carries no significance designation.

### E1. Structural statistics and direct prediction

The structural representation is central to ASGC because normalized fusion depends on the estimated in-strengths. E1 examines its value by comparing ASGC with GNNs that directly predict in-strengths or normalized fusion weights from observed edges, and with absolute in-strength regression using the same eight statistics.

**Both eight-feature regression formulations yield lower mean fused signal error than the evaluated direct GNNs.** ASGC reduces the mean error by 25.1%–66.6% relative to these GNNs across the four settings in Table S1. Absolute regression gives slightly lower means than residual calibration, with all four paired confidence intervals including zero. The comparison supports the shared structural representation; the relative performance of the two regression formulations remains statistically unresolved.

On METR-LA, GlobalMean yields lower fused signal error than ASGC, while ASGC achieves approximately 33% lower edge MAE relative to GlobalMean, as reported in Table A13. The comparison highlights the complementary roles of graph recovery and downstream aggregation metrics.

Detailed metrics: [Tables A5 and A13](REBUTTAL_EXPERIMENTS.md).

**Table S1. Mean fused signal error for direct prediction and ASGC (E1).**

| Dataset | Observation | GlobalMean | Direct-Strength | Direct-Weight | Direct-Same-Features | ASGC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 40% | 0.00661 | 0.01012 | 0.00937 | **0.00577** | 0̲.̲0̲0̲5̲7̲8̲ |
| Synthetic | 70% | 0.00315 | 0.00591 | 0.00554 | **0.00283** | 0̲.̲0̲0̲2̲8̲5̲ |
| METR-LA | 40% | **2.64139** | 5.06645 | 5.84709 | 2̲.̲8̲0̲6̲4̲6̲ | 2.90451 |
| METR-LA | 70% | **1.83406** | 2.64899 | 5.94009 | 1̲.̲9̲0̲7̲6̲8̲ | 1.98297 |

Raw-GAT and NodeMean reference errors are reported in Table S7; complete E1 comparisons, including edge MAE, are given in Tables A5 and A13.

[Synthetic summary](results/rebuttal/synthetic/e1_summary.csv) · [METR-LA summary](results/rebuttal/metr/e1_summary.csv) · [Synthetic paired results](results/rebuttal/synthetic/e1_paired.csv) · [METR-LA paired results](results/rebuttal/metr/e1_paired.csv)

### E2. Calibration of low-rank graph estimates

The in-strength representation is defined independently of the graph completion method. E2 evaluates its use with low-rank matrix completion, learning calibration parameters from the corresponding development completions. The low-rank estimator uses a maximum rank of 3, a singular-value threshold of 0.1, and 60 iterations.

**Calibration of low-rank graph estimates reduces in-strength and normalized weight errors in all four settings (Table S2).** The completed adjacency and edge MAE are preserved. The corresponding fused signal error reductions range from 29.5% to 61.0% in Table S7.

Detailed metrics: [Tables A6 and A14](REBUTTAL_EXPERIMENTS.md).

**Table S2. In-strength and fusion-weight errors for low-rank graph completion before and after calibration (E2).**

| Dataset | Observation | E<sub>c</sub> before → after | E<sub>w</sub> before → after | Missing-edge MAE |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | 40% | 1̲3̲.̲2̲1̲8̲6̲ → **3.7896** | 0̲.̲1̲9̲9̲2̲ → **0.0838** | 0.2991 |
| Synthetic | 70% | 5̲.̲9̲4̲2̲6̲ → **2.4819** | 0̲.̲1̲1̲1̲4̲ → **0.0514** | 0.2694 |
| METR-LA | 40% | 1̲8̲.̲5̲0̲3̲8̲ → **14.9475** | 0̲.̲5̲6̲4̲0̲ → **0.3977** | 0.1331 |
| METR-LA | 70% | 1̲1̲.̲3̲9̲7̲6̲ → **9.6900** | 0̲.̲3̲1̲9̲5̲ → **0.2552** | 0.1329 |

Fused signal errors for the same low-rank completions are reported in Table S7; edge MAE is unchanged by calibration.

[Synthetic summary](results/rebuttal/synthetic/e2_summary.csv) · [METR-LA summary](results/rebuttal/metr/e2_summary.csv) · [Synthetic paired results](results/rebuttal/synthetic/e2_paired.csv) · [METR-LA paired results](results/rebuttal/metr/e2_paired.csv)

### E3. Graph-size scalability

E3 examines aggregation accuracy and computational efficiency on synthetic graphs of 10, 20, 40, and 80 nodes generated from the original graph and signal families. Independent development and test graphs are used at each size under a common DenseGAT training protocol, detailed in Table A3 and its accompanying description.

**At 80 nodes, mean fused signal error decreases by 49.3%–56.1% relative to Raw-GAT, with calibration times of 2.60–2.67 ms on a single-threaded CPU.** Table S3 reports improvements in seven of eight settings, including both observation ratios at 20, 40, and 80 nodes; the 10-node, 70% condition has a 3.6% increase. The timings cover calibration separately from GAT training and graph completion. The scalability experiment uses the evaluated synthetic graph family; real-data validation uses 20-node METR-LA graphs.

Detailed metrics: [Table A3](REBUTTAL_EXPERIMENTS.md).

**Table S3. Fusion error and calibration time across synthetic graph sizes (E3).**

| Nodes | Observation | Raw-GAT E<sub>x</sub> | ASGC E<sub>x</sub> | Reduction | Calibration time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 40% | 0̲.̲0̲0̲8̲4̲5̲8̲9̲6̲ | **0.00693758** | 18.0% | 0.62 |
| 10 | 70% | **0.00434130** | 0̲.̲0̲0̲4̲4̲9̲6̲4̲3̲ | -3.6% | 0.64 |
| 20 | 40% | 0̲.̲0̲0̲3̲1̲9̲2̲2̲0̲ | **0.00304699** | 4.5% | 0.86 |
| 20 | 70% | 0̲.̲0̲0̲1̲7̲2̲5̲4̲1̲ | **0.00145048** | 15.9% | 0.85 |
| 40 | 40% | 0̲.̲0̲0̲1̲5̲7̲4̲9̲8̲ | **0.00110181** | 30.0% | 1.46 |
| 40 | 70% | 0̲.̲0̲0̲0̲9̲4̲2̲4̲6̲ | **0.00058084** | 38.4% | 1.52 |
| 80 | 40% | 0̲.̲0̲0̲1̲7̲3̲9̲6̲5̲ | **0.00088194** | 49.3% | 2.67 |
| 80 | 70% | 0̲.̲0̲0̲0̲7̲8̲0̲2̲2̲ | **0.00034278** | 56.1% | 2.60 |

Relative reductions are calculated from the unrounded original values.

Additional timing and memory measurements are reported in Table A3.

[Full results](results/rebuttal/scale/e3_scale_summary.csv)

### E4. Error propagation and realized fusion accuracy

Eqs. (7)–(8) characterize how in-strength errors propagate to normalized weights and fused signals. E4 examines the relationship between these bounds and realized aggregation accuracy in the 20 original synthetic scenarios, using each method's normalization denominator.

**The weight-error bound and actual weight error decrease together in 16 of the 20 original scenarios (Table S4).** For fused signals, the bound and actual error each decrease in 16 scenarios: 13 joint decreases, six decreases in one quantity only, and one with neither decreasing. The differences reflect the dependence of realized fusion error on the node signals and their alignment with weight errors. E4 thus connects the deterministic error-propagation analysis to the observed changes in fusion accuracy.

Detailed metrics: [Table A4](REBUTTAL_EXPERIMENTS.md).

**Table S4. Changes in deterministic bounds and realized errors (E4).**

| Metric | Scenarios | Bound lower | Error lower | Both lower | Bound only | Error only | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E<sub>w</sub> | 20 | 16 | 16 | 16 | 0 | 0 | 4 |
| E<sub>x</sub> | 20 | 16 | 16 | 13 | 3 | 3 | 1 |

[Summary](results/rebuttal/bounds/e4_bound_summary.csv) · [Per-scenario results](results/rebuttal/bounds/e4_bound_scenarios.csv)

### E5. Comparison with development-tuned direct predictors

To assess the value of graph-derived structural calibration under shared reference supervision, E5 extends E1 by comparing ASGC with development-tuned direct predictors. For each direct GNN objective, three hyperparameter configurations are assessed through four-fold graph-grouped development validation and three random initializations. The selected GNNs are evaluated on independent test graphs, and their results are averaged across the three initializations. Visible-Ridge provides an additional comparison by estimating in-strength from signal descriptors and observed incoming and outgoing weight sums and edge counts.

**Under shared reference supervision, ASGC reduces mean fused signal error by 25.6%–65.7% relative to the development-tuned direct GNNs (Table S5).** Seven of eight graph-level paired 95% bootstrap intervals favor ASGC and exclude zero. Relative to Visible-Ridge, the mean error decreases by 7.2%–38.2%, with all four paired intervals including zero.

Detailed metrics: [Tables A7–A9 and A15–A17](REBUTTAL_EXPERIMENTS.md).

**Table S5. Mean fused signal error against development-tuned direct predictors (E5).**

| Dataset | Observation | Direct-Strength | Direct-Weight | Visible-Ridge | ASGC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 40% | 0.0087 | 0.0131 | 0̲.̲0̲0̲7̲8̲ | **0.0058** |
| Synthetic | 70% | 0̲.̲0̲0̲3̲8̲ | 0.0060 | 0.0046 | **0.0029** |
| METR-LA | 40% | 6.5055 | 6.2079 | 3̲.̲1̲3̲0̲0̲ | **2.9045** |
| METR-LA | 70% | 2.8690 | 5.7797 | 2̲.̲5̲3̲0̲3̲ | **1.9830** |

The shared Raw-GAT reference is reported in Table S7. Tables A7–A9 and A15–A17 provide the full comparisons and training details.

[Synthetic summary](results/rebuttal/followup/synthetic/e5_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e5_summary.csv) · [Synthetic paired results](results/rebuttal/followup/synthetic/e5_paired.csv) · [METR-LA paired results](results/rebuttal/followup/METR-LA/e5_paired.csv)

### E6. Calibration with limited complete reference data

E6 examines data-efficient calibration under the representative-development-graph assumption in Section 3.3. The fraction of complete development graphs is varied from 25% to 100%, with test graph estimates held fixed and up to 12 reference subsets evaluated at each fraction.

**Using one complete METR-LA development graph reduces mean fused signal error by 37.8% and 28.0% relative to Raw-GAT at 40% and 70% observation, respectively (Table S6).** These values average all four single-graph subsets under the representative-development-graph assumption. On synthetic graphs, mean fused signal error decreases as the reference set increases from five to twenty graphs. The results characterize calibration with limited complete reference information.

Detailed metrics: [Tables A10 and A18](REBUTTAL_EXPERIMENTS.md).

**Table S6. Mean fused signal error across reference-data fractions (E6).**

| Dataset | Development graphs | Fraction | Fusion error (40% observation) | Fusion error (70% observation) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | 5 | 25% | 0.006278 | 0.00335 |
| Synthetic | 10 | 50% | 0.005849 | 0.00291 |
| Synthetic | 15 | 75% | 0̲.̲0̲0̲5̲8̲4̲7̲ | 0̲.̲0̲0̲2̲8̲7̲ |
| Synthetic | 20 | 100% | **0.005782** | **0.00285** |
| METR-LA | 1 | 25% | 3.036470 | 2.02893 |
| METR-LA | 2 | 50% | **2.885279** | **1.95424** |
| METR-LA | 3 | 75% | 2̲.̲8̲9̲7̲8̲1̲2̲ | 1̲.̲9̲7̲0̲5̲0̲ |
| METR-LA | 4 | 100% | 2.904507 | 1.98297 |

Raw-GAT reference errors are given in Table S7. Weight errors and variation across reference subsets are reported in Tables A10 and A18.

[Synthetic summary](results/rebuttal/followup/synthetic/e6_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e6_summary.csv)

### E7. Applicability across graph completion methods

E7 examines the applicability of the calibration principle across learning-based, low-rank, and averaging-based estimators. The experiment evaluates GAT, low-rank completion, NodeMean, and GlobalMean, learning a calibrator from the corresponding development completions for each estimator while preserving its completed adjacency.

**Mean fused signal error decreases in 14 of 16 settings, including all settings for GAT, low-rank completion, and NodeMean (Table S7).** For GlobalMean, calibration improves fusion at 40% observation on both datasets, while error increases by approximately 1.8% at 70% observation. The original METR-LA results report reductions of 40.5% and 29.7% relative to Raw-GAT; the corresponding supplementary common-protocol values are 40.5% and 29.6%.

Detailed metrics: [Tables A11 and A19](REBUTTAL_EXPERIMENTS.md).

**Table S7. Fusion error before and after calibration across graph completion methods (E7).**

| Dataset | Completion | Fusion error (40% observation) before → after | Reduction | Fusion error (70% observation) before → after | Reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| Synthetic | Raw-GAT | 0̲.̲0̲0̲6̲9̲4̲0̲3̲3̲ → 0.00578173 | 16.7% | 0̲.̲0̲0̲3̲1̲4̲6̲4̲4̲ → **0.00285298** | 9.3% |
| Synthetic | LowRank | 0.01010570 → 0̲.̲0̲0̲5̲5̲8̲6̲4̲5̲ | 44.7% | 0.00745886 → 0̲.̲0̲0̲2̲9̲0̲8̲4̲8̲ | 61.0% |
| Synthetic | NodeMean | 0.00751973 → **0.00490226** | 34.8% | 0.00356328 → 0.00301520 | 15.4% |
| Synthetic | GlobalMean | **0.00661376** → 0.00610972 | 7.6% | **0.00314592** → 0.00320114 | -1.8% |
| METR-LA | Raw-GAT | 4.87849 → 2.90451 | 40.5% | 2.81763 → 1.98297 | 29.6% |
| METR-LA | LowRank | 3.73062 → 2.61571 | 29.9% | 2.77481 → 1.95554 | 29.5% |
| METR-LA | NodeMean | 3̲.̲4̲8̲0̲8̲9̲ → **2.52041** | 27.6% | 2̲.̲2̲9̲2̲6̲8̲ → **1.83130** | 20.1% |
| METR-LA | GlobalMean | **2.64139** → 2̲.̲5̲6̲4̲2̲4̲ | 2.9% | **1.83406** → 1̲.̲8̲6̲7̲6̲6̲ | -1.8% |

Relative reductions are calculated from the unrounded original values.

[Synthetic summary](results/rebuttal/followup/synthetic/e7_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e7_summary.csv) · [Synthetic paired results](results/rebuttal/followup/synthetic/e7_paired.csv) · [METR-LA paired results](results/rebuttal/followup/METR-LA/e7_paired.csv)

### E8. Transfer across missingness patterns

E8 examines whether a calibrator learned under uniform missingness retains its effectiveness when the observation pattern changes. The experiment uses 180 synthetic masks spanning uniform, target-biased, and block missingness at three observation ratios. ASGC retains its original calibration parameters, while the direct GNNs use the E5 hyperparameters and are trained under either matched or uniform missingness; the two regimes coincide for uniform missingness.

**ASGC achieves lower mean fused signal error than both evaluated direct GNNs in all nine missingness settings under either training regime (Table S8).** Relative to Raw-GAT, calibration reduces mean error in six settings, with increases under target-biased missingness at 40% and block missingness at 40% and 55%. This comparison characterizes transfer across observation patterns relative to both direct prediction and the initial graph estimate.

Detailed metrics: [Table A21](REBUTTAL_EXPERIMENTS.md).

**Table S8. Mean fused signal error under structured missingness patterns (E8).**

| Missingness pattern | Observation | Raw-GAT E<sub>x</sub> | ASGC E<sub>x</sub> | Matched strength | Matched weight | Transfer strength | Transfer weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 40% | 0̲.̲0̲0̲6̲1̲3̲ | **0.00540** | 0.00618 | 0.01137 | 0.00618 | 0.01137 |
| Uniform | 55% | 0.00514 | **0.00450** | 0̲.̲0̲0̲5̲0̲5̲ | 0.00895 | 0̲.̲0̲0̲5̲0̲5̲ | 0.00895 |
| Uniform | 70% | 0̲.̲0̲0̲3̲8̲2̲ | **0.00300** | 0.00395 | 0.00820 | 0.00395 | 0.00820 |
| Target-biased | 40% | **0.00580** | 0̲.̲0̲0̲6̲0̲4̲ | 0.00737 | 0.01192 | 0.00776 | 0.01106 |
| Target-biased | 55% | 0̲.̲0̲0̲5̲1̲8̲ | **0.00483** | 0.00586 | 0.01080 | 0.00618 | 0.00945 |
| Target-biased | 70% | 0̲.̲0̲0̲3̲9̲5̲ | **0.00361** | 0.00470 | 0.00959 | 0.00466 | 0.00841 |
| Block | 40% | **0.00616** | 0̲.̲0̲0̲6̲3̲1̲ | 0.00688 | 0.01003 | 0.00750 | 0.01241 |
| Block | 55% | **0.00511** | 0̲.̲0̲0̲5̲7̲3̲ | 0.00581 | 0.00755 | 0.00626 | 0.01036 |
| Block | 70% | 0̲.̲0̲0̲4̲3̲5̲ | **0.00335** | 0.00441 | 0.00583 | 0.00462 | 0.00807 |

[Full metrics](results/rebuttal/followup/e8_summary.csv) · [Paired results](results/rebuttal/followup/e8_paired.csv)

### E9. Regularization for fusion-weight estimation

E9 examines how the ridge penalty affects fusion-weight estimation by evaluating seven penalty values through graph-grouped development cross-validation. Feature standardization is estimated from the training graphs within each fold.

**The original ridge penalties, λ=1 for synthetic data and λ=100 for METR-LA, minimize development fusion-weight error among the evaluated values (Table S9).** METR-LA fused signal error is minimized at λ=10. The distinction reflects the dependence of normalized weights on graph structure and the additional dependence of fused signal error on the aggregated signals. The selected penalties follow the original fusion-weight estimation objective.

Detailed metrics: [Tables A12 and A20](REBUTTAL_EXPERIMENTS.md).

**Table S9. Development-set regularization sensitivity (E9).**

| λ | Synthetic E<sub>w</sub> | Synthetic E<sub>x</sub> | METR-LA E<sub>w</sub> | METR-LA E<sub>x,2</sub><sup>METR</sup> |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0.06822 | 0.00462 | 0.3600 | 2.5358 |
| 0.1 | 0̲.̲0̲6̲8̲1̲9̲ | 0̲.̲0̲0̲4̲6̲1̲ | 0.3599 | 2.5343 |
| 1.0 | **0.06815** | **0.00458** | 0.3586 | 2.5217 |
| 10.0 | 0.06963 | 0.00476 | 0̲.̲3̲5̲2̲4̲ | **2.4747** |
| 100.0 | 0.07502 | 0.00509 | **0.3506** | 2̲.̲4̲9̲1̲7̲ |
| 1000.0 | 0.07977 | 0.00535 | 0.3709 | 2.7854 |
| 10000.0 | 0.08101 | 0.00543 | 0.3857 | 3.0070 |

[Synthetic summary](results/rebuttal/followup/synthetic/e9_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e9_summary.csv)

### Additional feature ablation and signal profiles

The new feature ablation isolates the contribution of the structural statistics by comparing feature sets under a common node-wise feasible projection. The original AggregateBasic experiment uses four statistics—the observed and predicted missing incoming weight sums and their respective edge counts—with graph-wide projection, whereas the manuscript describes three statistics: preliminary in-strength and the two weight sums.

Table S10 retains the original result for reference and reports feature sets under the common projection. **The full eight-feature representation yields the lowest mean weight and fused signal errors among the tested sets under the common node-wise projection.** Together with the regression comparison in E1, this result supports the joint use of the eight statistics for fusion-weight estimation.

The five synthetic signal profiles represent different forms of signal heterogeneity: a baseline without offsets, moderate and severe balanced two-camp profiles with offset coefficients of ±1.75 and ±3.0, a minority-outlier profile with approximately 20% of nodes assigned coefficient −3.25 and a compensating majority offset, and a three-camp profile with independent templates scaled by 2.25. Offsets are applied in preference-logit space using column-centered templates normalized by their maximum absolute entries, followed by the inverse transformation, missing-signal imputation, and normalization.

Detailed metrics: [Table A2](REBUTTAL_EXPERIMENTS.md).

**Table S10. Feature ablation under a common node-wise projection, with the original AggregateBasic result for reference.**

| Method | Projection | E<sub>w</sub> | E<sub>x</sub> |
| --- | --- | ---: | ---: |
| AggregateFull | paper-node-wise | **0.0689** | **0.00443** |
| BiasOnly | paper-node-wise | 0.0813 | 0.00545 |
| historical-four | historical-graph-wide | 0.0715 | 0.00496 |
| historical-four | paper-node-wise | 0̲.̲0̲7̲1̲7̲ | 0̲.̲0̲0̲4̲9̲7̲ |
| paper-three | paper-node-wise | 0.0818 | 0.00549 |

The historical-four result with graph-wide projection corresponds to the original AggregateBasic row. Table A2 reports all feature sets under both projections.

[Full ablation](results/rebuttal/aggregate/aggregate_basic_summary.csv) · [Per-scenario data](results/rebuttal/aggregate/aggregate_basic_scenarios.csv)

## Statistical analysis and reproducibility

Graph-level paired inference averages observation masks and random initializations within each graph. The 95% bootstrap intervals use 5,000 graph-level resamples; descriptive standard deviations for E1 and E2 are calculated across scenarios. The paired contrasts are exploratory and unadjusted for multiple comparisons. Detailed metrics and sign-flip tests are available in [the supplementary results](REBUTTAL_EXPERIMENTS.md) and the [associated numerical data](results/rebuttal/). The [Reproducibility Guide](docs/REBUTTAL_REPRODUCTION.md) documents data requirements and computational procedures, including the conditions for reproducing the synthetic and METR-LA experiments.
