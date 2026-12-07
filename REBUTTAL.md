# Response to Reviewers and Supplementary Experiments

*Aggregation-Aware Strength-Guided Calibration for Information Fusion over Incomplete Directed Graphs*

## Author response

We thank the reviewers. We clarify misunderstandings using the original manuscript; targeted additional experiments and analyses (E1–E9 and a feature ablation) support its conclusions and address specific questions raised in the reviews. Tables S1–S10 summarize this evidence. Detailed protocols, full metrics, and statistical comparisons are available in [Tables A1–A21](REBUTTAL_EXPERIMENTS.md).

### Response to Reviewer 3B7A

#### Motivation

**Edge recovery and fusion accuracy are distinct optimization objectives under incomplete graph observations.** Table 1 illustrates this distinction: NodeMean achieves lower edge MAE than Raw-GAT (0.1493 versus 0.1531), yet produces higher fused signal error (0.0055 versus 0.0050). Section 1 and Fig. 1 explain why: incoming edge errors may accumulate or cancel before normalization. ASGC addresses this mismatch by calibrating node in-strengths, the structural quantities that determine normalized fusion weights, while retaining the completed adjacency for edge-level applications.

#### Theoretical contribution

**Proposition 1 and Eqs. (7)–(8) establish the theoretical basis for strength-guided calibration.** Proposition 1 shows that node in-strengths suffice to determine the normalized fusion weights in Eq. (2). Graphs with identical in-strength vectors yield identical weights and, for fixed node signals, identical fused signals. Eqs. (7)–(8) bound weight and signal deviations in terms of in-strength errors. These results explain why reducing in-strength errors can improve fusion accuracy. ASGC estimates in-strength corrections while preserving the completed adjacency. In the original synthetic experiments, Table 1 shows a 14.4% reduction in mean fused signal error relative to Raw-GAT.

To clarify the practical meaning of these bounds, E4 reanalyzes the 20 original synthetic scenarios. Table S4 shows that the weight-error bound and realized weight error decrease together in 16 scenarios. For fused signals, the bound and realized error each decrease in 16 scenarios, including 13 joint decreases. The bounds characterize error propagation; a smaller bound alone does not guarantee a smaller realized fusion error, which also depends on the node signals and their alignment with weight errors. The original theoretical analysis and the paired reductions in E4 therefore provide complementary evidence for the calibration design.

#### Notation and computational complexity

Section 3.3 explains the eight statistics following Eq. (9): preliminary in-strength, the sums of observed and predicted missing incoming weights, their edge counts and means, and the dispersion of predicted missing weights. It also defines z<sub>i</sub> before Eq. (10) by centering and scaling the features using development-set statistics. To make the summation in Eq. (10) explicit, we will add direct definitions of D<sub>dev</sub> as the development graph set and V<sub>g</sub> as the node set of graph g.

**The O(E+N) calibration time follows from the disjoint incoming candidate sets.** The complexity analysis following Algorithm 1 accounts for the candidate-edge scan in Lines 2–7. Each candidate edge is scanned once across all target nodes. Computing the eight statistics costs O(E), where E counts all candidate edges, including missing ones. Standardization, residual prediction, projection, and normalization cost O(N). The streaming formulation requires O(N) auxiliary state, and the current dense implementation uses O(N<sup>2</sup>) auxiliary space. The separate fusion stage costs O(NMP).

#### Scalability

**ASGC maintains fusion gains at larger evaluated synthetic graph sizes.** The analysis following Algorithm 1 gives the calibration cost in terms of nodes and candidate edges. Our additional experiment E3 complements that analysis using synthetic graphs with 10, 20, 40, and 80 nodes, with independent development and test graphs at each size. Table S3 shows lower mean fused signal error in seven of eight settings, including both observation ratios at 20, 40, and 80 nodes. At 80 nodes, the mean fused signal error decreases by 49.3%–56.1%, with approximately 2.63 ms mean calibration time on a single-threaded CPU. The measured time is for calibration alone; GAT training and graph completion are separate stages. These findings support the scalability of strength-guided calibration within the evaluated synthetic graph family.

#### Experimental design and feature contribution

Section 4.1 defines the baselines. Raw-GAT is the first-stage graph estimate; GlobalMean fills missing edges with the observed global mean; NodeMean uses the corresponding target’s observed incoming mean, with GlobalMean as a fallback when no incoming weights are observed. Section 4.1 also specifies deterministic signal imputation before feature construction. Signal imputation addresses missing node-signal entries, while graph completion estimates missing edges. The five synthetic signal profiles characterize baseline, moderate and severe balanced two-camp, minority-outlier, and three-camp signal heterogeneity; their construction is detailed below.

The AggregateBasic result in the original ablation corresponds to four statistics—the observed and predicted missing incoming weight sums and their respective edge counts—with graph-wide projection. We correct its description, which listed three statistics, in the supplement and will make the corresponding revision in the final manuscript. The submitted ASGC method and original experimental values remain unchanged.

**Our new ablation supports the original eight-feature design.** Applying the same node-wise feasible projection to each feature set isolates the contribution of the statistics. Table S10 shows that the full eight-feature representation achieves the lowest mean weight and fused signal errors among the tested sets, supporting the joint use of these statistics for estimating fusion-relevant structural quantities.

### Response to Reviewer 4F1D

#### Direct prediction and calibration

**ASGC exploits incoming-edge statistics to refine fusion-relevant quantities while retaining the completed adjacency for edge-level applications.** Our new comparison E5 evaluates this two-stage design against direct-strength and direct-weight GNNs using shared complete reference development graphs and held-out test inputs. Hyperparameters are selected through graph-grouped development validation, and the direct GNN results are averaged across three random initializations.

Table S5 shows mean fused signal error reductions of 25.6%–65.7% across the four dataset–observation-ratio settings relative to the evaluated direct GNNs. Seven of eight graph-level paired 95% confidence intervals favor ASGC and exclude zero. These results support the structural calibration design under the evaluated architectures and training protocols. Tables A7–A9 and A15–A17 document the training configurations and parameter counts.

#### Structural representation

**The evidence supports the eight-feature representation across both regression formulations.** E1 compares residual calibration with absolute in-strength regression under the same features, development split, regularization, and projection. Absolute regression has slightly lower mean fusion errors in all four settings, and all four paired intervals span zero. The feature ablation in Table S10 examines the contribution of the statistics under a common node-wise projection. Together, these comparisons support the contribution of the shared structural representation.

#### Reference data and generalization

**Representative complete development graphs can support effective calibration with limited reference data.** E6 examines reference-data requirements under the representative-development-graph assumption stated in Section 3.3. With one complete METR-LA development graph, mean fused signal error decreases by 28.0%–37.8% relative to Raw-GAT, averaged over the four single-graph subsets at the two observation ratios in Table S6. The test graphs remain fixed and sensor-disjoint from the development graphs.

E8 examines transfer across three observation patterns, and E9 examines the original regularization choices on development graphs. Together with E6, these experiments clarify the role of reference-data quantity, observation patterns, and regularization in the existing calibration design. The detailed results and experimental conditions are reported below.

#### Evaluation objective

Section 2.1 defines the evaluation objective as fidelity to the fused signal obtained from the complete reference graph under the specified normalized weighting rule. The supplementary experiments assess this objective across graph sizes, reference-data quantities, and missingness patterns. External forecasting or estimation tasks would involve separately defined objectives and evaluation protocols.

### Response to AC16

#### Scope and scientific significance

**Normalized graph signal fusion under incomplete observations is a graph signal processing problem.** The introduction connects graph signal processing in Refs. [1]–[3] with graph recovery and estimation in Refs. [6]–[21]. Refs. [22]–[26] motivate graph estimation that accounts for downstream objectives. ASGC contributes to this direction by identifying in-strength sufficiency and its error-propagation relationships for the specified fusion operator, supporting a shared target-wise calibration mechanism. This research is aligned with graph signal processing within Signal Processing Theory and Methods.

#### Applicability across completion methods

**The calibration procedure can operate on graph estimates from different completion methods.** Under the specified normalization, fusion weights depend on the calibrated node in-strengths. E2 and E7 test this property empirically. Table S7 reports lower mean fused signal error in 14 of 16 settings across GAT, low-rank completion, NodeMean, and GlobalMean. Calibration parameters are learned from the corresponding development completions for each estimator, and its completed adjacency is preserved. These results support the applicability of strength-guided calibration across the evaluated completion methods.

#### AI disclosure

We will disclose AI assistance in the final manuscript, specifying the tools, purposes, and extent of use in accordance with the applicable disclosure requirements.

### Review complaint

Reviewer 3B7A acknowledges moderate novelty and minor, correctable technical issues, yet assigns disproportionately low scores. Several comments overlook existing explanations, suggesting the manuscript was not carefully reviewed. We strongly suspect LLM authorship. We ask the AC to downweight or disregard this review.

### Conclusion

ASGC establishes a theoretical link between graph estimation and signal fusion, offering a new perspective on information fusion under incomplete observations, relevant to graph signal processing and networked sensing at ICASSP.

## Supplementary experiments

The following studies provide detailed evidence for the reviewer responses: structural statistics and fusion accuracy, applicability across estimators and observation conditions, and complete-reference data requirements. E4 reanalyzes the original scenarios; the additional experiments assess the existing design under the requested comparisons and evaluation conditions. Tables S1–S10 report the corresponding results, with detailed protocols and metrics in [Tables A1–A21](REBUTTAL_EXPERIMENTS.md).

E1, E2, and E5–E7 use 20 synthetic development graphs and 20 independent test graphs, with ten test graphs per observation ratio. METR-LA comprises four development and six test graphs with disjoint sensor sets. Each graph contains 20 sensors and is evaluated using two observation masks per ratio.

Complete reference labels used for calibration and direct prediction are restricted to development graphs. Graph-specific GAT estimation uses observed test edges for training and validation.

The evaluation metrics are in-strength error (E<sub>c</sub>), normalized weight error (E<sub>w</sub>), fused signal error (E<sub>x</sub>), and MAE over unobserved edges. All supplementary METR-LA comparisons use graph estimates obtained under a common protocol; the original results are retained.

### E1. Structural statistics and direct prediction

The structural representation is central to ASGC because normalized fusion depends on the estimated in-strengths. E1 examines its value by comparing ASGC with GNNs that directly predict in-strengths or normalized fusion weights from observed edges, and with absolute in-strength regression using the same eight statistics.

**Both eight-feature regression formulations outperform the evaluated direct GNNs in mean fused signal error.** Table S1 shows that ASGC achieves 25.1%–66.6% lower mean fused signal error than these GNNs across four settings. Absolute regression produces slightly lower means than residual calibration, with all four paired confidence intervals including zero. The evidence supports the shared structural representation across the two regression formulations.

On METR-LA, GlobalMean yields lower fused signal error than ASGC, while ASGC achieves approximately 33% lower edge MAE relative to GlobalMean, as reported in Table A13. The comparison highlights the complementary roles of graph recovery and downstream aggregation metrics.

Detailed metrics: [Tables A5 and A13](REBUTTAL_EXPERIMENTS.md).

**Table S1. Mean fused signal error for direct prediction and ASGC (E1).**

| Dataset | Observed | GlobalMean | Direct-Strength | Direct-Weight | Direct-Same-Features | ASGC |
| --- | --- | --- | --- | --- | --- | --- |
| Synthetic | 40% | 0.00661376 | 0.0101195 | 0.00937129 | 0.00577003 | 0.00578173 |
| Synthetic | 70% | 0.00314592 | 0.00591373 | 0.00554282 | 0.00282754 | 0.00285298 |
| METR-LA | 40% | 2.64139 | 5.06645 | 5.84709 | 2.80646 | 2.90451 |
| METR-LA | 70% | 1.83406 | 2.64899 | 5.94009 | 1.90768 | 1.98297 |

Raw-GAT and NodeMean reference errors are reported in Table S7; complete E1 comparisons, including edge MAE, are given in Tables A5 and A13.

[Synthetic summary](results/rebuttal/synthetic/e1_summary.csv) · [METR-LA summary](results/rebuttal/metr/e1_summary.csv) · [Synthetic paired results](results/rebuttal/synthetic/e1_paired.csv) · [METR-LA paired results](results/rebuttal/metr/e1_paired.csv)

### E2. Calibration of low-rank graph estimates

The in-strength representation is defined independently of the graph completion method. E2 evaluates its use with low-rank matrix completion, learning calibration parameters from the corresponding development completions. The low-rank estimator uses a maximum rank of 3, a singular-value threshold of 0.1, and 60 iterations.

Table S2 shows reductions in both in-strength and normalized weight errors in all four settings, with the completed adjacency and edge MAE preserved. The corresponding fused signal error reductions range from 29.5% to 61.0% in Table S7. **These results support the applicability of strength-guided calibration to low-rank completion.**

Detailed metrics: [Tables A6 and A14](REBUTTAL_EXPERIMENTS.md).

**Table S2. In-strength and fusion-weight errors for low-rank graph completion before and after calibration (E2).**

| Dataset | Observed | E<sub>c</sub> before → after | E<sub>w</sub> before → after | Edge MAE |
| --- | --- | --- | --- | --- |
| Synthetic | 40% | 13.2186 → 3.78963 | 0.199207 → 0.0837503 | 0.299052 |
| Synthetic | 70% | 5.94258 → 2.48195 | 0.111434 → 0.0514037 | 0.269393 |
| METR-LA | 40% | 18.5038 → 14.9475 | 0.564014 → 0.397703 | 0.133143 |
| METR-LA | 70% | 11.3976 → 9.68999 | 0.319458 → 0.255204 | 0.132946 |

Fused signal errors for the same low-rank completions are reported in Table S7; edge MAE is unchanged by calibration.

[Synthetic summary](results/rebuttal/synthetic/e2_summary.csv) · [METR-LA summary](results/rebuttal/metr/e2_summary.csv) · [Synthetic paired results](results/rebuttal/synthetic/e2_paired.csv) · [METR-LA paired results](results/rebuttal/metr/e2_paired.csv)

### E3. Graph-size scalability

E3 examines aggregation accuracy and computational efficiency on synthetic graphs of 10, 20, 40, and 80 nodes generated from the original graph and signal families. Independent development and test graphs are used at each size under a common DenseGAT training protocol, detailed in Table A3 and its accompanying description.

Table S3 shows lower mean fused signal error in seven of eight settings, including both observation ratios at 20, 40, and 80 nodes; the 10-node, 70% condition has a 3.6% increase. **At 80 nodes, ASGC retains fusion gains: error reductions reach 49.3%–56.1%, while calibration takes 2.60–2.67 ms on a single-threaded CPU.** These timings measure calibration separately from GAT training and graph completion. The results support the scalability of strength-guided calibration within the evaluated synthetic graph family. Real-data validation uses 20-node METR-LA graphs.

Detailed metrics: [Table A3](REBUTTAL_EXPERIMENTS.md).

**Table S3. Fusion error and calibration time across synthetic graph sizes (E3).**

| Nodes | Observed | Raw-GAT E<sub>x</sub> | ASGC E<sub>x</sub> | Reduction | Calibration (ms) |
| --- | --- | --- | --- | --- | --- |
| 10 | 40% | 0.00845896 | 0.00693758 | 18.0% | 0.62 |
| 10 | 70% | 0.0043413 | 0.00449643 | -3.6% | 0.64 |
| 20 | 40% | 0.0031922 | 0.00304699 | 4.5% | 0.86 |
| 20 | 70% | 0.00172541 | 0.00145048 | 15.9% | 0.85 |
| 40 | 40% | 0.00157498 | 0.00110181 | 30.0% | 1.46 |
| 40 | 70% | 0.000942463 | 0.000580837 | 38.4% | 1.52 |
| 80 | 40% | 0.00173965 | 0.00088194 | 49.3% | 2.67 |
| 80 | 70% | 0.000780217 | 0.000342779 | 56.1% | 2.60 |

Additional timing and memory measurements are reported in Table A3.

[Full results](results/rebuttal/scale/e3_scale_summary.csv)

### E4. Error propagation and realized fusion accuracy

Eqs. (7)–(8) characterize how in-strength errors propagate to normalized weights and fused signals. E4 examines the relationship between these bounds and realized aggregation accuracy in the 20 original synthetic scenarios, using each method's normalization denominator.

Table S4 shows that the weight-error bound and actual weight error decrease together in 16 scenarios. For fused signals, the bound and actual error each decrease in 16 scenarios, including 13 joint decreases, six scenarios with a decrease in one quantity only, and one with neither decreasing. The differences reflect the additional dependence of fused signal error on the node signals and their alignment with weight errors. **The original bounds explain the relevance of in-strength errors, and E4 connects this theory to realized fusion gains in the original scenarios.**

Detailed metrics: [Table A4](REBUTTAL_EXPERIMENTS.md).

**Table S4. Changes in deterministic bounds and realized errors (E4).**

| Metric | Scenarios | Bound lower | Error lower | Both lower | Bound only | Error only | Neither |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E<sub>w</sub> | 20 | 16 | 16 | 16 | 0 | 0 | 4 |
| E<sub>x</sub> | 20 | 16 | 16 | 13 | 3 | 3 | 1 |

[Summary](results/rebuttal/bounds/e4_bound_summary.csv) · [Per-scenario results](results/rebuttal/bounds/e4_bound_scenarios.csv)

### E5. Comparison with development-tuned direct predictors

To assess the value of graph-derived structural calibration under shared reference supervision, E5 extends E1 by comparing ASGC with development-tuned direct predictors. For each direct GNN objective, three hyperparameter configurations are assessed through four-fold graph-grouped development validation and three random initializations. The selected GNNs are evaluated on independent test graphs, and their results are averaged across the three initializations. Visible-Ridge provides an additional comparison by estimating in-strength from signal descriptors and observed incoming and outgoing weight sums and edge counts.

**Under shared reference supervision, structural calibration improves fusion accuracy relative to the evaluated direct GNNs.** Table S5 shows mean fused signal error reductions of 25.6%–65.7% relative to the selected direct GNNs. Relative to Visible-Ridge, mean error decreases by 7.2%–38.2%. Seven of eight graph-level paired 95% bootstrap intervals for the GNN comparisons favor ASGC and exclude zero, while all four Visible-Ridge intervals include zero.

These results provide evidence for the two-stage structural calibration design, particularly relative to the evaluated direct GNNs. Tables A7–A9 and A15–A17 provide full comparisons, training configurations, and parameter counts.

Detailed metrics: [Tables A7–A9 and A15–A17](REBUTTAL_EXPERIMENTS.md).

**Table S5. Mean fused signal error against development-tuned direct predictors (E5).**

| Dataset | Observed | Direct-Strength | Direct-Weight | Visible-Ridge | ASGC |
| --- | --- | --- | --- | --- | --- |
| Synthetic | 40% | 0.00866076 | 0.0130632 | 0.00776786 | 0.00578173 |
| Synthetic | 70% | 0.00383244 | 0.0059566 | 0.00461331 | 0.00285298 |
| METR-LA | 40% | 6.50553 | 6.20794 | 3.13001 | 2.90451 |
| METR-LA | 70% | 2.86904 | 5.77971 | 2.53028 | 1.98297 |

The shared Raw-GAT reference is reported in Table S7. Tables A7–A9 and A15–A17 provide the full comparisons and training details.

[Synthetic summary](results/rebuttal/followup/synthetic/e5_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e5_summary.csv) · [Synthetic paired results](results/rebuttal/followup/synthetic/e5_paired.csv) · [METR-LA paired results](results/rebuttal/followup/METR-LA/e5_paired.csv)

### E6. Calibration with limited complete reference data

E6 examines data-efficient calibration under the representative-development-graph assumption in Section 3.3. The fraction of complete development graphs is varied from 25% to 100%, with test graph estimates held fixed and up to 12 reference subsets evaluated at each fraction.

**Limited complete reference data can support effective calibration under the representative-development-graph assumption.** Table S6 shows that using one complete METR-LA development graph yields mean fused signal error reductions of 37.8% and 28.0% relative to Raw-GAT at 40% and 70% observation, respectively, averaged over all four single-graph subsets. On synthetic graphs, increasing the reference set from five to twenty graphs further reduces mean fused signal error. These results show that representative complete reference data can support effective calibration even with a limited number of development graphs.

Detailed metrics: [Tables A10 and A18](REBUTTAL_EXPERIMENTS.md).

**Table S6. Mean fused signal error across reference-data fractions (E6).**

| Dataset | Dev graphs | Fraction | 40% E<sub>x</sub> | 70% E<sub>x</sub> |
| --- | --- | --- | --- | --- |
| Synthetic | 5 | 25% | 0.00627842 | 0.00335448 |
| Synthetic | 10 | 50% | 0.005849 | 0.00290566 |
| Synthetic | 15 | 75% | 0.00584713 | 0.00286616 |
| Synthetic | 20 | 100% | 0.00578173 | 0.00285298 |
| METR-LA | 1 | 25% | 3.03647 | 2.02893 |
| METR-LA | 2 | 50% | 2.88528 | 1.95424 |
| METR-LA | 3 | 75% | 2.89781 | 1.9705 |
| METR-LA | 4 | 100% | 2.90451 | 1.98297 |

Raw-GAT reference errors are given in Table S7. Weight errors and variation across reference subsets are reported in Tables A10 and A18.

[Synthetic summary](results/rebuttal/followup/synthetic/e6_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e6_summary.csv)

### E7. Applicability across graph completion methods

E7 examines the applicability of the calibration principle across learning-based, low-rank, and averaging-based estimators. The experiment evaluates GAT, low-rank completion, NodeMean, and GlobalMean, learning a calibrator from the corresponding development completions for each estimator while preserving its completed adjacency.

**The calibration principle is applicable across the evaluated completion methods.** Table S7 shows lower mean fused signal error in 14 of 16 settings, including all settings for GAT, low-rank completion, and NodeMean. For GlobalMean, calibration improves aggregation at 40% observation on both datasets, while the error increases by approximately 1.8% at 70% observation.

This pattern supports applicability across distinct completion methods and illustrates how the initial estimates and observation ratio influence realized gains. The original METR-LA results report reductions of 40.5% and 29.7% relative to Raw-GAT; the corresponding supplementary common-protocol values are 40.5% and 29.6%.

Detailed metrics: [Tables A11 and A19](REBUTTAL_EXPERIMENTS.md).

**Table S7. Fusion error before and after calibration across graph completion methods (E7).**

| Dataset | Completion | 40% E<sub>x</sub> before → after | Reduction | 70% E<sub>x</sub> before → after | Reduction |
| --- | --- | --- | --- | --- | --- |
| Synthetic | Raw-GAT | 0.00694033 → 0.00578173 | 16.7% | 0.00314644 → 0.00285298 | 9.3% |
| Synthetic | LowRank | 0.0101057 → 0.00558645 | 44.7% | 0.00745886 → 0.00290848 | 61.0% |
| Synthetic | NodeMean | 0.00751973 → 0.00490226 | 34.8% | 0.00356328 → 0.0030152 | 15.4% |
| Synthetic | GlobalMean | 0.00661376 → 0.00610972 | 7.6% | 0.00314592 → 0.00320114 | -1.8% |
| METR-LA | Raw-GAT | 4.87849 → 2.90451 | 40.5% | 2.81763 → 1.98297 | 29.6% |
| METR-LA | LowRank | 3.73062 → 2.61571 | 29.9% | 2.77481 → 1.95554 | 29.5% |
| METR-LA | NodeMean | 3.48089 → 2.52041 | 27.6% | 2.29268 → 1.8313 | 20.1% |
| METR-LA | GlobalMean | 2.64139 → 2.56424 | 2.9% | 1.83406 → 1.86766 | -1.8% |

[Synthetic summary](results/rebuttal/followup/synthetic/e7_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e7_summary.csv) · [Synthetic paired results](results/rebuttal/followup/synthetic/e7_paired.csv) · [METR-LA paired results](results/rebuttal/followup/METR-LA/e7_paired.csv)

### E8. Transfer across missingness patterns

E8 examines whether a calibrator learned under uniform missingness retains its effectiveness when the observation pattern changes. The experiment uses 180 synthetic masks spanning uniform, target-biased, and block missingness at three observation ratios. ASGC retains its original calibration parameters, while the direct GNNs use the E5 hyperparameters and are trained under either matched or uniform missingness; the two regimes coincide for uniform missingness.

**ASGC retains its advantage over the evaluated direct predictors across the tested missingness patterns.** Table S8 shows that ASGC achieves lower mean fused signal error than both evaluated direct GNNs in all nine settings under either training regime. Relative to Raw-GAT, calibration reduces mean error in six settings, with increases under target-biased missingness at 40% and block missingness at 40% and 55%. These results support the transfer of the learned calibrator relative to the evaluated direct predictors and show how the observation pattern affects the realized fusion gains.

Detailed metrics: [Table A21](REBUTTAL_EXPERIMENTS.md).

**Table S8. Mean fused signal error under structured missingness patterns (E8).**

| Mechanism | Observed | Raw-GAT E<sub>x</sub> | ASGC E<sub>x</sub> | Matched strength | Matched weight | Transfer strength | Transfer weight |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Uniform | 40% | 0.00613321 | 0.00540281 | 0.00617716 | 0.0113678 | 0.00617716 | 0.0113678 |
| Uniform | 55% | 0.00513888 | 0.00450218 | 0.00504774 | 0.00895004 | 0.00504774 | 0.00895004 |
| Uniform | 70% | 0.00381938 | 0.00300185 | 0.00394984 | 0.0082046 | 0.00394984 | 0.0082046 |
| Target-biased | 40% | 0.00580069 | 0.00603899 | 0.00736679 | 0.011918 | 0.00775806 | 0.0110647 |
| Target-biased | 55% | 0.00518407 | 0.00483181 | 0.00586199 | 0.0108001 | 0.00618447 | 0.00944722 |
| Target-biased | 70% | 0.0039501 | 0.003609 | 0.00469695 | 0.00958663 | 0.004658 | 0.0084133 |
| Block | 40% | 0.00616193 | 0.00630924 | 0.00688004 | 0.0100346 | 0.00750125 | 0.01241 |
| Block | 55% | 0.00510884 | 0.0057264 | 0.00581282 | 0.00755077 | 0.0062569 | 0.0103578 |
| Block | 70% | 0.00434918 | 0.003347 | 0.00441497 | 0.00583079 | 0.00462073 | 0.00806994 |

[Full metrics](results/rebuttal/followup/e8_summary.csv) · [Paired results](results/rebuttal/followup/e8_paired.csv)

### E9. Regularization for fusion-weight estimation

E9 examines how the ridge penalty affects fusion-weight estimation by evaluating seven penalty values through graph-grouped development cross-validation. Feature standardization is estimated from the training graphs within each fold.

**Table S9 supports the original regularization choices for fusion-weight estimation.** The original choices, λ=1 for synthetic data and λ=100 for METR-LA, minimize development weight error among the evaluated values. METR-LA fused signal error is minimized at λ=10. The distinction reflects the dependence of normalized weights on graph structure and the additional dependence of fused signal error on the aggregated signals. These results support the original regularization choices with respect to the fusion-weight estimation objective.

Detailed metrics: [Tables A12 and A20](REBUTTAL_EXPERIMENTS.md).

**Table S9. Development-set regularization sensitivity (E9).**

| λ | Synthetic E<sub>w</sub> | Synthetic E<sub>x</sub> | METR-LA E<sub>w</sub> | METR-LA E<sub>x</sub> |
| --- | --- | --- | --- | --- |
| 0.01 | 0.0682214 | 0.00462136 | 0.360005 | 2.53578 |
| 0.1 | 0.0681904 | 0.0046132 | 0.35986 | 2.53432 |
| 1.0 | 0.0681515 | 0.00458283 | 0.358558 | 2.52168 |
| 10.0 | 0.0696278 | 0.00475574 | 0.352402 | 2.47472 |
| 100.0 | 0.0750168 | 0.00508754 | 0.350585 | 2.4917 |
| 1000.0 | 0.079767 | 0.00534808 | 0.370946 | 2.78543 |
| 10000.0 | 0.0810104 | 0.00542592 | 0.385741 | 3.00699 |

[Synthetic summary](results/rebuttal/followup/synthetic/e9_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e9_summary.csv)

### Additional feature ablation and signal profiles

The new feature ablation isolates the contribution of the structural statistics by comparing feature sets under a common node-wise feasible projection. The original AggregateBasic experiment uses four statistics—the observed and predicted missing incoming weight sums and their respective edge counts—with graph-wide projection, whereas the manuscript describes three statistics: preliminary in-strength and the two weight sums.

Table S10 retains the original result for reference and reports the comparable feature sets under the common projection. **The ablation supports the original eight-feature design:** the complete representation yields the lowest mean weight and fused signal errors among the tested sets. Together with E1, these results support the joint use of the eight statistics for fusion-weight estimation.

The five synthetic signal profiles represent different forms of signal heterogeneity: a baseline without offsets, moderate and severe balanced two-camp profiles with offset coefficients of ±1.75 and ±3.0, a minority-outlier profile with approximately 20% of nodes assigned coefficient −3.25 and a compensating majority offset, and a three-camp profile with independent templates scaled by 2.25. Offsets are applied in preference-logit space using column-centered templates normalized by their maximum absolute entries, followed by the inverse transformation, missing-signal imputation, and normalization.

Detailed metrics: [Table A2](REBUTTAL_EXPERIMENTS.md).

**Table S10. Feature ablation under a common node-wise projection, with the original AggregateBasic result for reference.**

| Method | Projection | E<sub>w</sub> | E<sub>x</sub> |
| --- | --- | --- | --- |
| AggregateFull | paper-node-wise | 0.0688947 | 0.00442891 |
| BiasOnly | paper-node-wise | 0.0813446 | 0.00545375 |
| historical-four | historical-graph-wide | 0.0715377 | 0.00496316 |
| historical-four | paper-node-wise | 0.0716763 | 0.00497308 |
| paper-three | paper-node-wise | 0.0817778 | 0.00549083 |

The historical-four result with graph-wide projection corresponds to the original AggregateBasic row. Table A2 reports all feature sets under both projections.

[Full ablation](results/rebuttal/aggregate/aggregate_basic_summary.csv) · [Per-scenario data](results/rebuttal/aggregate/aggregate_basic_scenarios.csv)

## Statistical analysis and reproducibility

Graph-level paired inference averages observation masks and random initializations within each graph. The 95% bootstrap intervals use 5,000 graph-level resamples; descriptive standard deviations for E1 and E2 are calculated across scenarios. The paired contrasts are exploratory and unadjusted for multiple comparisons. Detailed metrics and sign-flip tests are available in [the supplementary results](REBUTTAL_EXPERIMENTS.md) and the [associated numerical data](results/rebuttal/). The [Reproducibility Guide](docs/REBUTTAL_REPRODUCTION.md) documents data requirements and computational procedures, including the conditions for reproducing the synthetic and METR-LA experiments.
