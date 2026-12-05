# Response to Reviewers and Supplementary Experiments
*Aggregation-Aware Strength-Guided Calibration for Information Fusion over Incomplete Directed Graphs*

## Author response

We thank all reviewers for their constructive comments. We address aggregation fidelity (C1), calibration (C2), generalization (C3), and clarity (C4). To respond to the reviews, we conducted supplementary experiments E1–E9 and a feature ablation, summarized in Tables S1–S10. Detailed experimental protocols and results are available in [Tables A1–A21](REBUTTAL_EXPERIMENTS.md).

### Response to Reviewer 387A

Reviewer 387A acknowledges moderate novelty and minor, correctable technical issues, yet recommends Marginal Reject. We believe this assessment undervalues the scientific contribution of our work.

#### Motivation (C1)

We aim to improve aggregation accuracy under incomplete graph observations (Section 1, Fig. 1). Incoming edge errors may accumulate or cancel before normalization, so better edge recovery alone does not ensure more accurate aggregation. In Table 1, NodeMean achieves lower edge MAE than Raw-GAT (0.1493 versus 0.1531) but produces higher fused signal error (0.0055 versus 0.0050). This discrepancy motivates aggregation-aware calibration: refining the structural quantities that determine downstream fusion while retaining the estimated adjacency for edge-level applications.

#### Theoretical significance (C1, C3)

Proposition 1 establishes the sufficiency of in-strength for the normalized fusion operator in Eq. (2): graphs with identical in-strength vectors yield identical fusion weights and, for fixed signals, identical fused signals. Eqs. (7)–(8) characterize the propagation of in-strength errors to normalized weights and fused signals. These results guide strength calibration with unchanged edge predictions, connecting the mathematical analysis to a concrete method design. ASGC reduces mean fused signal error by 14.4% in the original synthetic comparison (Table 1). New analysis E4 (Table S4) further shows reductions in 16 of 20 original scenarios.

The deterministic bounds describe worst-case deviations and guide the choice of calibration target; a tighter bound does not by itself guarantee a reduction in realized error. E4 distinguishes the two: weight-error bounds and realized weight errors decrease together in 16 scenarios, whereas fused signal bounds and realized signal errors decrease together in 13. The latter also depends on node signals and their alignment with weight errors. The mathematical results and the empirical gains thus serve complementary roles in establishing the rationale and effectiveness of aggregation-aware calibration.

#### Scalability (C3)

New synthetic experiments (E3, Table S3) assess graph sizes of 10, 20, 40, and 80 nodes using separate development and test graphs at each size. Calibration improves mean fused signal error in seven of eight settings, including both observation ratios at 20, 40, and 80 nodes. At 80 nodes, the reduction reaches 49.3%–56.1%, with a mean calibration time of approximately 2.63 ms on a single-threaded CPU. These results support the extension of aggregation-aware calibration to larger graphs within the evaluated synthetic family. The timing measures the calibration stage, not GAT training or complete end-to-end processing.

#### Notation and complexity (C4)

Section 3.3 explains the eight statistics immediately after Eq. (9): preliminary in-strength, observed and predicted missing incoming sums, their edge counts and means, and the dispersion of predicted missing weights. It also defines $z_i$ before Eq. (10) through feature centering and scaling with development-set statistics. $D_{dev}$ denotes the development graph set and $V_g$ denotes the node set of graph $g$.

Regarding Algorithm 1, disjoint incoming candidate sets across target nodes yield $O(E+N)$ calibration time, where $E$ counts all candidate edges, including missing ones. Each target contributes only its own incoming candidates to the total scan. The eight-dimensional standardization, residual prediction, projection, and normalization require $O(N)$ time. The streaming formulation uses $O(N)$ auxiliary state, while the dense implementation uses $O(N^2)$ auxiliary space. The separate fusion cost is $O(NMP)$, as stated in the manuscript.

#### Experimental clarifications (C2, C4)

Section 4.1 defines Raw-GAT, GlobalMean, and NodeMean and specifies deterministic imputation before feature construction. Missing signal entries are handled by preprocessing; incomplete edges define the graph completion problem. The five signal profiles describe signal heterogeneity and are specified in the supplementary section below. The AggregateBasic row in the original ablation corresponds to the historical four-feature implementation with graph-wide projection; its description is corrected in Table S10 and Table A2. Under a common node-wise feasible projection, the eight-feature representation achieves the lowest mean weight and fused signal errors among the tested feature sets. This supports the joint use of the eight statistics for fusion-weight estimation. The submitted main method and original results remain unchanged.

### Response to Reviewers AC15 and 4F1D

#### Reviewer AC15 (scope and significance, C1, C3)

ASGC targets normalized fusion under incomplete graph observations, a graph signal processing problem motivated by Refs. [22]–[26]. The introduction connects graph signal processing (Refs. [1]–[3]) with graph recovery and estimation (Refs. [6]–[21]), and Refs. [22]–[26] motivate estimation that accounts for downstream objectives. This objective aligns with Graph Signal Processing (TM-GSP) within Signal Processing Theory and Methods. The theoretical contribution identifies in-strength as sufficient for the specified operator and establishes its error-propagation relationships, giving a mathematical basis for a shared target-wise calibration mechanism.

The low-rank comparison (E2, Table S2) first examines calibration beyond GAT; E7 (Table S7) extends this comparison to four completion methods, reducing fused signal error in 14 of 16 settings across GAT, low-rank completion, NodeMean, and GlobalMean. Each calibrator is fitted to the corresponding development completions and preserves the estimated adjacency. E1 and E5 (Tables S1 and S5) provide direct-prediction comparisons, while the original METR-LA results show fused signal error reductions of 40.5% and 29.7%. These findings support the broader applicability of the strength-guided calibration principle and its relevance to downstream signal processing. We acknowledge the AI-disclosure request.

#### Reviewer 4F1D (direct prediction and generalization, C2, C3)

We appreciate Reviewer 4F1D’s recognition of the novelty and significance of our work. Regarding C2, our two-stage design exploits structural statistics while preserving completed adjacency. In E5 (Table S5), direct-strength and direct-weight GNNs use the same complete reference development graphs and held-out test inputs. We select hyperparameters by graph-grouped development validation and evaluate three random initializations; the detailed training configurations and parameter counts are reported in Tables A7–A9 and A15–A17. ASGC achieves 25.6%–65.7% lower mean fused signal error than the selected direct GNNs across the four dataset–observation-ratio settings. Seven of eight graph-level paired 95% intervals favor ASGC and exclude zero. These comparisons support the design under the tested architectures and training protocols.

While E5 evaluates the complete two-stage design against direct predictors, E1 (Table S1) examines the role of its eight-feature representation through residual and absolute in-strength regression. Both formulations achieve lower mean fused signal error than the tested direct GNNs. Absolute regression yields slightly lower means than residual calibration, with all four paired confidence intervals including zero; the evidence therefore supports the shared representation without establishing a residual-regression advantage. On METR-LA, GlobalMean also yields lower fused signal error than ASGC, whereas ASGC attains approximately 33% lower edge MAE. The feature ablation (Table S10) complements this comparison by varying the feature set under a common projection. Together, these experiments support the structural representation and the importance of evaluating graph recovery alongside aggregation accuracy.

Regarding C3, the theoretical bounds guide calibration, while the empirical comparisons assess realized aggregation accuracy. As defined in Section 2.1, the evaluation target is the fused signal obtained from the complete reference graph under the specified normalized in-strength weighting rule. This is a graph-based reference-fusion objective; optimality for an external forecasting or estimation task is a distinct question that is not evaluated here. E4 (Table S4) provides the scenario-level evidence discussed above, including cases where a tighter bound does not coincide with lower realized error.

E6 (Table S6) demonstrates data-efficient calibration in the evaluated setting: with one complete reference development graph, mean METR-LA fused signal error is 28.0%–37.8% lower than Raw-GAT, averaged across all four one-graph subsets at the two observation ratios. The test graphs remain unchanged and sensor-disjoint from development graphs. Section 3.3 assumes representative development graphs; E6 assesses their required quantity within this setting rather than removing that assumption. E3 (Table S3) supports graph-size scalability. E8 (Table S8) examines transfer across observation patterns: uniform-missingness calibration outperforms both tested direct GNNs in all nine synthetic settings under either direct-predictor training regime and improves upon Raw-GAT in six. E9 (Table S9) supports the original regularization choices through development-set fusion-weight error. Together, these experiments characterize the applicability of calibration across graph sizes, reference-data quantities, and observation patterns.

Several comments in Reviewer 387A's review suggest the manuscript was not carefully reviewed; I strongly suspect review [387A] was written by an LLM.

### Conclusion

In summary, ASGC establishes a theoretically grounded framework for aggregation-aware graph inference, bridging graph structure estimation and downstream signal fusion. These theoretical and methodological contributions open new perspectives on information fusion under incomplete observations, holding significant value for graph signal processing and networked sensing at ICASSP.

## Supplementary experiments

The supplementary experiments examine the contribution of structural statistics to aggregation accuracy, the applicability of strength-guided calibration, and its dependence on complete reference information (Tables S1–S10). E1, E2, and E5–E7 evaluate 20 synthetic development graphs and 20 independent test graphs, with ten test graphs at each observation ratio. METR-LA comprises four development and six test graphs with disjoint sensor sets; each graph contains 20 sensors and is evaluated under two observation masks per ratio. Complete reference labels are restricted to the development graphs for calibration and direct prediction; graph-specific GAT estimation uses only observed test edges for training and validation. We evaluate in-strength error ($E_c$), normalized weight error ($E_w$), fused signal error ($E_x$), and MAE over unobserved edges. All supplementary METR-LA comparisons use graph estimates obtained under a common protocol. The original results remain unchanged.

### E1. Direct prediction

To assess the value of graph-derived statistics for downstream fusion, E1 compares ASGC with GNNs that directly predict in-strength or normalized fusion weights from observed edges. Absolute in-strength regression using the same eight statistics further examines the role of the shared representation. Table S1 shows that ASGC reduces mean fused signal error by 25.1%–66.6% relative to the direct GNNs across the four settings. Absolute regression achieves slightly lower mean errors than residual calibration, with all four paired confidence intervals including zero. These results support the value of the eight-feature representation across regression formulations. On METR-LA, GlobalMean achieves lower fused signal error than ASGC, while ASGC reduces edge MAE by approximately 33% relative to GlobalMean (Table A13). This comparison highlights the distinct roles of graph recovery and aggregation accuracy when assessing incomplete-graph inference.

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

### E2. Low-rank completion

The sufficiency of in-strength for normalized fusion suggests that strength-guided calibration can also refine graph estimates obtained without GAT. E2 tests this implication using low-rank matrix completion, with the calibrator learned from the corresponding development completions. Table S2 shows that calibration reduces both in-strength and normalized weight errors in all four settings while preserving the completed adjacency and its edge MAE. The improvements in structural quantities are accompanied by fused signal error reductions of 29.5%–61.0% (Table S7). These results connect the refinement of in-strength to downstream aggregation gains and support the applicability of the calibration principle to low-rank graph completion. The low-rank estimator uses a maximum rank of 3, a singular-value threshold of 0.1, and 60 iterations; detailed results are given in Tables A6 and A14.

Detailed metrics: [Tables A6 and A14](REBUTTAL_EXPERIMENTS.md).

**Table S2. In-strength and fusion-weight errors for low-rank graph completion before and after calibration (E2).**

| Dataset | Observed | E_c before → after | E_w before → after | Edge MAE |
| --- | --- | --- | --- | --- |
| Synthetic | 40% | 13.2186 → 3.78963 | 0.199207 → 0.0837503 | 0.299052 |
| Synthetic | 70% | 5.94258 → 2.48195 | 0.111434 → 0.0514037 | 0.269393 |
| METR-LA | 40% | 18.5038 → 14.9475 | 0.564014 → 0.397703 | 0.133143 |
| METR-LA | 70% | 11.3976 → 9.68999 | 0.319458 → 0.255204 | 0.132946 |

Fused signal errors for the same low-rank completions are reported in Table S7; edge MAE is unchanged by calibration.

[Synthetic summary](results/rebuttal/synthetic/e2_summary.csv) · [METR-LA summary](results/rebuttal/metr/e2_summary.csv) · [Synthetic paired results](results/rebuttal/synthetic/e2_paired.csv) · [METR-LA paired results](results/rebuttal/metr/e2_paired.csv)

### E3. Graph-size scalability

To examine whether calibration remains effective as graph size increases, E3 extends the original synthetic graph family to 10, 20, 40, and 80 nodes, with independent development and test graphs at each size and at most 60 DenseGAT training epochs. Table S3 shows reductions in mean fused signal error in seven of eight settings, including both observation ratios at 20, 40, and 80 nodes; the 10-node case at 70% observation exhibits a 3.6% increase. At 80 nodes, the reductions reach 49.3%–56.1%, while calibration takes 2.60–2.67 ms on a single-threaded CPU. The combination of aggregation gains and low calibration time supports the scalability of the proposed calibration within the evaluated synthetic graph family. The timing excludes GAT training and graph completion; additional measurements are reported in Table A3.

Detailed metrics: [Table A3](REBUTTAL_EXPERIMENTS.md).

**Table S3. Fusion error and calibration time across synthetic graph sizes (E3).**

| Nodes | Observed | Raw-GAT E_x | ASGC E_x | Reduction | Calibration (ms) |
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

### E4. Deterministic bounds

Eqs. (7)–(8) provide a theoretical rationale for reducing in-strength error, and E4 examines how this rationale relates to realized aggregation accuracy. We evaluate the deterministic bounds and actual errors in the 20 original synthetic scenarios, using each method's normalization denominator. Table S4 shows that weight-error bounds and actual weight errors decrease together in 16 scenarios. For fused signals, the bound and actual error each decrease in 16 scenarios, with 13 joint decreases and six scenarios in which only one decreases. This difference is consistent with the fusion operator: normalized weights depend on in-strength, while realized fused signal errors also depend on the node signals and their alignment with weight errors. The bounds thus guide the choice of calibration target, whereas the scenario-level results provide empirical evidence of the resulting aggregation gains and clarify why a tighter bound does not guarantee lower realized error.

Detailed metrics: [Table A4](REBUTTAL_EXPERIMENTS.md).

**Table S4. Changes in deterministic bounds and realized errors (E4).**

| Metric | Scenarios | Bound lower | Error lower | Both lower | Bound only | Error only | Neither |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E_w | 20 | 16 | 16 | 16 | 0 | 0 | 4 |
| E_x | 20 | 16 | 16 | 13 | 3 | 3 | 1 |

[Summary](results/rebuttal/bounds/e4_bound_summary.csv) · [Per-scenario results](results/rebuttal/bounds/e4_bound_scenarios.csv)

### E5. Evaluation against direct predictors

E5 extends the direct-prediction comparison in E1 to assess the two-stage design under a common reference-supervision protocol and more extensive model selection. Each direct GNN objective is evaluated using three hyperparameter configurations, graph-grouped four-fold development cross-validation, and three random initializations. Visible-Ridge provides an additional comparison using signal descriptors and observed incoming and outgoing weight sums and edge counts (29 parameters on synthetic graphs and 17 on METR-LA). Table S5 shows mean fused signal error reductions of 25.6%–65.7% relative to the selected direct GNNs and 7.2%–38.2% relative to Visible-Ridge. Seven of eight graph-level paired 95% bootstrap intervals for the GNN comparisons favor ASGC and exclude zero; all four Visible-Ridge intervals include zero. The results support the effectiveness of retaining graph estimation and refining its fusion-relevant statistics, particularly relative to the evaluated direct GNNs, under the tested supervision and model-selection conditions.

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

### E6. Calibration with limited reference data

Complete reference graphs provide supervision for calibration. E6 examines the amount of such information required to obtain aggregation gains by varying the development set from 25% to 100% while holding test graph estimates fixed, evaluating up to 12 subsets at each fraction. Table S6 shows that using one complete METR-LA reference graph reduces mean fused signal error by 37.8% and 28.0% relative to Raw-GAT at 40% and 70% observation, respectively, averaged over all four single-graph subsets. On synthetic graphs, increasing the reference set from five to twenty graphs further reduces mean fused signal error. These results support data-efficient calibration under the representative-development-graph assumption in Section 3.3: substantial aggregation gains can be obtained with limited complete reference data in the evaluated setting.

Detailed metrics: [Tables A10 and A18](REBUTTAL_EXPERIMENTS.md).

**Table S6. Mean fused signal error across reference-data fractions (E6).**

| Dataset | Dev graphs | Fraction | 40% E_x | 70% E_x |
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

To examine the generality of the calibration principle beyond the low-rank comparison in E2, E7 evaluates four graph completion methods: GAT, low-rank completion, NodeMean, and GlobalMean. A calibrator is learned from the corresponding development completions for each estimator, preserving its completed adjacency. Table S7 shows lower mean fused signal error in 14 of 16 settings, including all settings for GAT, low-rank completion, and NodeMean. For GlobalMean, calibration improves aggregation at 40% observation on both datasets, whereas error increases by approximately 1.8% at 70% observation. These findings support the applicability of strength-guided calibration across learning-based, low-rank, and averaging-based estimators, with its realized gains depending on the initial graph estimates and observation ratio.

Detailed metrics: [Tables A11 and A19](REBUTTAL_EXPERIMENTS.md).

**Table S7. Fusion error before and after calibration across graph completion methods (E7).**

| Dataset | Completion | 40% E_x before → after | Reduction | 70% E_x before → after | Reduction |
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

### E8. Structured missingness

The distribution of missing edges can affect the structural statistics used for calibration. E8 examines transfer across uniform, target-biased, and block missingness using 180 synthetic observation masks at three observation ratios. ASGC is fitted under uniform missingness; the direct GNNs retain the E5 hyperparameters and are trained under either matched or uniform missingness, with the regimes coinciding for uniform missingness. Table S8 shows that ASGC achieves lower mean fused signal error than both direct GNNs in all nine settings under either regime. Relative to Raw-GAT, calibration reduces mean error in six settings, with increases for target-biased missingness at 40% and block missingness at 40% and 55%. The results support transfer relative to the evaluated direct predictors and show how the distribution of observed edges influences the realized aggregation gains.

Detailed metrics: [Table A21](REBUTTAL_EXPERIMENTS.md).

**Table S8. Mean fused signal error under structured missingness patterns (E8).**

| Mechanism | Observed | Raw-GAT E_x | ASGC E_x | Matched strength | Matched weight | Transfer strength | Transfer weight |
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

The ridge penalty controls the estimation of calibration parameters. E9 examines its influence on fusion-weight estimation by evaluating seven penalty values through graph-grouped development cross-validation, estimating feature standardization from the training graphs in each fold. Table S9 shows that the original choices of $\lambda=1$ for synthetic data and $\lambda=100$ for METR-LA minimize development weight error among the evaluated values, while METR-LA fused signal error is minimized at $\lambda=10$. The distinction reflects the dependence of normalized weights on graph structure and of fused signal errors additionally on the signals being aggregated. The results therefore support the original regularization choices with respect to the fusion-weight estimation objective.

Detailed metrics: [Tables A12 and A20](REBUTTAL_EXPERIMENTS.md).

**Table S9. Development-set regularization sensitivity (E9).**

| λ | Synthetic E_w | Synthetic E_x | METR-LA E_w | METR-LA E_x |
| --- | --- | --- | --- | --- |
| 0.01 | 0.0682214 | 0.00462136 | 0.360005 | 2.53578 |
| 0.1 | 0.0681904 | 0.0046132 | 0.35986 | 2.53432 |
| 1.0 | 0.0681515 | 0.00458283 | 0.358558 | 2.52168 |
| 10.0 | 0.0696278 | 0.00475574 | 0.352402 | 2.47472 |
| 100.0 | 0.0750168 | 0.00508754 | 0.350585 | 2.4917 |
| 1000.0 | 0.079767 | 0.00534808 | 0.370946 | 2.78543 |
| 10000.0 | 0.0810104 | 0.00542592 | 0.385741 | 3.00699 |

[Synthetic summary](results/rebuttal/followup/synthetic/e9_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e9_summary.csv)

### Feature ablation and signal profiles

To assess the contribution of the structural representation examined in E1, the feature ablation compares feature sets under a common node-wise feasible projection. The original AggregateBasic experiment uses four statistics—the observed and predicted missing incoming weight sums and their respective edge counts—with graph-wide projection, whereas the manuscript describes three statistics: preliminary in-strength and the two weight sums. Table S10 reports the original result for reference and the comparable feature sets under the common projection. The complete eight-feature representation achieves the lowest mean weight and fused signal errors among the tested sets, supporting the joint use of the eight statistics for fusion-weight estimation.

The five synthetic signal profiles represent different forms of signal heterogeneity: a baseline without offsets, moderate and severe balanced two-camp profiles (offset coefficients ±1.75 and ±3.0), a minority-outlier profile (approximately 20% of nodes, coefficient −3.25 with a compensating majority offset), and a three-camp profile (independent templates scaled by 2.25). Offsets are applied in preference-logit space using column-centered templates normalized by their maximum absolute entries, followed by the inverse transformation, missing-signal imputation, and normalization.

Detailed metrics: [Table A2](REBUTTAL_EXPERIMENTS.md).

**Table S10. Feature ablation under a common node-wise projection, with the original AggregateBasic result for reference.**

| Method | Projection | E_w | E_x |
| --- | --- | --- | --- |
| AggregateFull | paper-node-wise | 0.0688947 | 0.00442891 |
| BiasOnly | paper-node-wise | 0.0813446 | 0.00545375 |
| historical-four | historical-graph-wide | 0.0715377 | 0.00496316 |
| historical-four | paper-node-wise | 0.0716763 | 0.00497308 |
| paper-three | paper-node-wise | 0.0817778 | 0.00549083 |

The historical-four result with graph-wide projection corresponds to the original AggregateBasic row. Table A2 reports all feature sets under both projections.

[Full ablation](results/rebuttal/aggregate/aggregate_basic_summary.csv) · [Per-scenario data](results/rebuttal/aggregate/aggregate_basic_scenarios.csv)

## Statistical analysis and reproducibility

Graph-level paired inference averages observation masks and random initializations within each graph. The 95% bootstrap intervals use 5,000 graph-level resamples; descriptive standard deviations for E1 and E2 are calculated across scenarios. Detailed metrics and unadjusted sign-flip tests are reported in [the supplementary results](REBUTTAL_EXPERIMENTS.md) and the [associated numerical data](results/rebuttal/). The [Reproducibility Guide](docs/REBUTTAL_REPRODUCTION.md) documents the data requirements and computational procedures, including the conditions for reproducing the synthetic and METR-LA experiments.
