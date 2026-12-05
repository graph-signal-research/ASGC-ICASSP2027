# Response to Reviewers and Supplementary Experiments
*Aggregation-Aware Strength-Guided Calibration for Information Fusion over Incomplete Directed Graphs*

## Author response

We sincerely thank all reviewers for their insightful comments. The reviews acknowledge the relevance of our work and identify minor technical issues, although their assessments of its contribution differ. In particular, we believe that Reviewer 387A’s recommendation undervalues the theoretical and methodological contributions of ASGC. We address four interrelated aspects: fusion fidelity (C1), calibration and direct prediction (C2), generalization (C3), and clarity (C4). We conducted supplementary experiments (E1–E9), with results and feature ablation presented in Tables S1–S10.

### Response to Reviewer 387A

Reviewer 387A acknowledges moderate novelty and clear extensions of existing methods, considers our work within scope, and identifies minor technical issues that can be corrected without altering the contribution or conclusions, yet recommends Marginal Reject. Given these assessments and Reviewer 4F1D’s recognition of the contribution, we believe this recommendation undervalues our work.

#### Motivation (C1)

Regarding C1, our motivation is articulated in Section 1 and Fig. 1: better edge recovery need not improve fusion fidelity. Incoming edge errors may accumulate or cancel before normalization, so individual edge accuracy alone does not determine the quality of the fused signal. Table 1 illustrates this discrepancy, with NodeMean attaining lower edge MAE but higher fusion error than Raw-GAT.

#### Theoretical significance (C1, C3)

Proposition 1 establishes in-strength sufficiency for the specified fusion operator, while Eqs. (7)–(8) characterize the propagation of strength errors to normalized weights and fused signals. Together, these results provide the theoretical basis for strength-guided calibration. Accordingly, ASGC reduces mean fusion error by 14.4% with unchanged edge predictions (Table 1). In additional analysis, E4 (Table S4) shows that weight-error bounds and realized weight errors jointly decrease in 16 of 20 scenarios; the corresponding fusion-error quantities jointly decrease in 13. These findings illustrate the role of both weights and node signals in fusion.

#### Scalability (C3)

Our new scalability experiments extend this benefit to 80-node synthetic graphs, where mean fusion error decreases by 49.3%–56.1% with a mean calibration time of approximately 2.63 ms (E3, Table S3). Moreover, the same calibration principle improves fusion across different graph completion methods (E7, Table S7). The significance of this analysis lies in identifying the structural quantity whose refinement can improve downstream signal fusion.

#### Notation and complexity (C4)

For C4, the submitted manuscript already addresses several of 387A’s questions. Section 3.3 explains the eight statistics immediately after Eq. (9) and defines $z_i$ before Eq. (10) by standardizing features with development-set statistics. Regarding computational complexity, the analysis following Algorithm 1 accounts for the candidate-edge scan in lines 2–7. Since incoming candidate sets are disjoint across target nodes, column-wise access yields $O(E+N)$ calibration time, where $E$ is the number of candidate edges. The streaming formulation requires $O(N)$ state, while the dense implementation uses $O(N^2)$ auxiliary space. As for notation, $D_{dev}$ denotes the development graph set and $V_g$ the node set of graph $g$.

#### Experimental clarifications (C4)

Section 4.1 defines Raw-GAT, GlobalMean, and NodeMean and specifies deterministic signal imputation before feature construction. Signal imputation and graph completion address two distinct forms of incomplete observation: missing node-signal entries and missing edges, respectively. The supplementary material further defines the five signal profiles and corrects the AggregateBasic description. Using the same node-wise feasible projection for each feature set, the ablation (Table S10) shows that the complete eight-feature representation achieves the lowest mean weight and fusion errors, underscoring the value of the feature design for fusion-weight estimation.

### Response to Reviewers AC15 and 4F1D

#### Reviewer AC15

Reviewer AC15 acknowledges the accessibility and general interest of the paper and the benefits of the proposed solution, while questioning its significance as a full paper. Our introduction connects graph signal processing (Refs. [1]–[3]) with graph recovery and estimation (Refs. [6]–[21]); Refs. [22]–[26] motivate our task-aware approach to a fundamental graph signal processing problem: preserving fusion fidelity under incomplete graph observations. This objective directly relates to the submitted topic, Graph Signal Processing (TM-GSP), within Signal Processing Theory and Methods. Our theoretical contribution identifies in-strength as sufficient for the specified fusion operator and characterizes how its errors affect the fused signal. The significance of this result lies in the broader applicability of the resulting aggregation-aware calibration principle, as evidenced by improved fusion in 14 of 16 settings across four graph completion methods with unchanged edge predictions (E7, Table S7). E1 and E5 (Tables S1 and S5) further substantiate the value of graph-derived structural information for fusion, while the original METR-LA results demonstrate practical relevance through fusion-error reductions of 40.5% and 29.7%. Collectively, these findings establish the relevance of aggregation-aware graph inference to downstream signal processing. We also acknowledge the AI-disclosure request.

#### Reviewer 4F1D

We appreciate Reviewer 4F1D’s recognition of the novelty and significance of our work. Regarding C2, our two-stage design exploits fusion-relevant structural information while preserving the completed adjacency. Because the fusion operator depends on normalized in-strength, reconstructed graphs provide a natural basis for estimating fusion weights. E5 (Table S5) evaluates this design against direct-strength and direct-weight GNNs using the same complete reference development graphs and held-out test inputs, with prediction objectives and training budgets reported separately. With development-set model selection and three random initializations, ASGC reduces mean fusion error by 25.6%–65.7% across four dataset–observation-ratio settings relative to these direct predictors. To examine the contribution of the structural representation, E1 (Table S1) compares residual calibration with absolute in-strength regression using identical features. The latter yields slightly lower mean fusion errors, with all paired confidence intervals including zero, highlighting the value of the shared representation. GlobalMean’s lower fusion error yet higher edge MAE on METR-LA further underscores the importance of jointly considering graph recovery and fusion fidelity. Collectively, these comparisons support graph estimation that explicitly accounts for downstream fusion.

Regarding C3, the error-propagation bounds explain why in-strength is a meaningful calibration target. As specified in Section 2.1, our objective is fidelity to complete-graph fusion, and Section 3.2 characterizes how in-strength errors propagate to normalized weights and ultimately to fused signals. E4 (Table S4) relates these bounds to realized errors in individual scenarios, illustrating the additional influence of the signals being aggregated. Thus, the theory guides the choice of calibration target, while the empirical results establish the fusion gains achieved in practice.

The applicability of this calibration principle also depends on observation patterns and the availability of complete reference graphs. E8 (Table S8) examines transfer across missingness patterns: ASGC, calibrated under uniform missingness, achieves lower mean fusion error than both tested direct GNNs in all nine synthetic mechanism–observation-ratio settings under either direct-GNN training regime, and improves upon Raw-GAT in six settings. These results demonstrate the potential of strength-guided calibration to transfer across observation patterns. E6 (Table S6) further examines reference-data requirements. On METR-LA, calibration with a single reference development graph reduces mean fusion error by 28.0%–37.8% relative to Raw-GAT, averaged across all one-graph subsets. Thus, useful calibration information can be learned with limited complete-reference supervision in the investigated setting. Finally, E9 (Table S9) substantiates the original regularization choices through development-set validation of fusion-weight estimation.

### Conclusion

In summary, ASGC establishes a theoretically grounded framework for aggregation-aware graph inference, bridging graph structure estimation and downstream signal fusion. These theoretical and methodological contributions open new perspectives on information fusion under incomplete observations, holding significant value for graph signal processing and networked sensing at ICASSP.

## Supplementary experiments

The supplementary experiments (Tables S1–S9) investigate the value of the structural representation, the applicability of calibration, and its reference-data requirements. E1, E2, and E5–E7 use 20 synthetic development graphs and 20 independent test graphs (10 per observation ratio). METR-LA comprises four development graphs and six test graphs with disjoint sensor sets, each containing 20 sensors and two observation masks per ratio. Complete reference labels for calibration and direct prediction are obtained exclusively from development graphs, while GAT estimation on test graphs uses observed edges for training and validation. Performance is evaluated in terms of in-strength error ($E_c$), normalized weight error ($E_w$), fused signal error ($E_x$), and MAE on unobserved edges. Supplementary METR-LA comparisons share reconstructions generated under the same protocol. The original results are retained; the tables present rounded values, with full-precision metrics available in the corresponding CSV files.

### E1. Direct prediction

The value of the structural representation can be assessed by comparing ASGC with direct prediction of in-strength and fusion weights. The two direct GNNs use directed message passing over observed edges, while an additional regression model estimates absolute in-strength from the same eight statistics as ASGC. As shown in Table S1, across the four experimental settings ASGC reduces mean fusion error by 25.1%–66.6% relative to the direct GNNs. Absolute in-strength regression achieves slightly lower mean fusion errors than residual calibration, with all four paired confidence intervals including zero. The favorable performance of both regression formulations highlights the value of the shared structural statistics for fusion-weight estimation. On METR-LA, GlobalMean attains lower mean fusion errors, while ASGC achieves approximately 33% lower edge MAE than GlobalMean. This contrast illustrates why graph recovery and signal fusion warrant joint evaluation.

Detailed metrics: [Tables A5 and A13](REBUTTAL_EXPERIMENTS.md).

**Table S1. Mean fused signal error for direct prediction and ASGC (E1).**

| Dataset | Observed | Raw-GAT | GlobalMean | NodeMean | Direct-Strength | Direct-Weight | Direct-Same-Features | ASGC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic | 40% | 0.00694033 | 0.00661376 | 0.00751973 | 0.0101195 | 0.00937129 | 0.00577003 | 0.00578173 |
| Synthetic | 70% | 0.00314644 | 0.00314592 | 0.00356328 | 0.00591373 | 0.00554282 | 0.00282754 | 0.00285298 |
| METR-LA | 40% | 4.87849 | 2.64139 | 3.48089 | 5.06645 | 5.84709 | 2.80646 | 2.90451 |
| METR-LA | 70% | 2.81763 | 1.83406 | 2.29268 | 2.64899 | 5.94009 | 1.90768 | 1.98297 |

[Synthetic summary](results/rebuttal/synthetic/e1_summary.csv) · [METR-LA summary](results/rebuttal/metr/e1_summary.csv) · [Synthetic paired results](results/rebuttal/synthetic/e1_paired.csv) · [METR-LA paired results](results/rebuttal/metr/e1_paired.csv)

### E2. Low-rank completion

To examine whether strength-guided calibration also benefits low-rank graph estimates, we apply the same calibration principle to SVD-based matrix completion, using a maximum rank of 3, a singular-value threshold of 0.1, and 60 iterations. Calibration is learned from the corresponding development graphs. Table S2 shows that in all four dataset–observation-ratio settings, mean in-strength, weight, and fusion errors decrease simultaneously, with fusion-error reductions of 29.5%–61.0%. The completed adjacency and its edge MAE remain unchanged, linking the fusion gains directly to the refinement of in-strength and the resulting normalized weights. The agreement between these findings and the GAT results illustrates the relevance of the proposed calibration principle to distinct graph completion methods.

Detailed metrics: [Tables A6 and A14](REBUTTAL_EXPERIMENTS.md).

**Table S2. Low-rank graph completion before and after calibration (E2).**

| Dataset | Observed | E_c before → after | E_w before → after | E_x before → after | Edge MAE |
| --- | --- | --- | --- | --- | --- |
| Synthetic | 40% | 13.2186 → 3.78963 | 0.199207 → 0.0837503 | 0.0101057 → 0.00558645 | 0.299052 |
| Synthetic | 70% | 5.94258 → 2.48195 | 0.111434 → 0.0514037 | 0.00745886 → 0.00290848 | 0.269393 |
| METR-LA | 40% | 18.5038 → 14.9475 | 0.564014 → 0.397703 | 3.73062 → 2.61571 | 0.133143 |
| METR-LA | 70% | 11.3976 → 9.68999 | 0.319458 → 0.255204 | 2.77481 → 1.95554 | 0.132946 |

[Synthetic summary](results/rebuttal/synthetic/e2_summary.csv) · [METR-LA summary](results/rebuttal/metr/e2_summary.csv) · [Synthetic paired results](results/rebuttal/synthetic/e2_paired.csv) · [METR-LA paired results](results/rebuttal/metr/e2_paired.csv)

### E3. Scale and runtime

To assess how calibration performs as graph size increases, we generate independent development and test graphs of 10, 20, 40, and 80 nodes from the original synthetic model and train DenseGAT for up to 60 epochs. As shown in Table S3, calibration reduces mean fusion error in seven of the eight settings, including both observation ratios at 20, 40, and 80 nodes; the error increases by 3.6% at 10 nodes and 70% observation. At 80 nodes, the reductions reach 49.3%–56.1%, while calibration takes 2.60–2.67 ms on a single-threaded CPU. The measured time includes feature extraction, regression, and projection, and the reported peak memory refers to temporary allocations during feature extraction. Together, the accuracy and timing results indicate that substantial fusion gains can be achieved with modest calibration time over the synthetic graph sizes examined.

Detailed metrics: [Table A3](REBUTTAL_EXPERIMENTS.md).

**Table S3. Fusion error and calibration time across synthetic graph sizes (E3).**

| Nodes | Observed | Raw-GAT E_x | ASGC E_x | Reduction | Calibration (ms) | Feature peak (B) |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 40% | 0.00845896 | 0.00693758 | 18.0% | 0.62 | 5653.0 |
| 10 | 70% | 0.0043413 | 0.00449643 | -3.6% | 0.64 | 5653.0 |
| 20 | 40% | 0.0031922 | 0.00304699 | 4.5% | 0.86 | 11896.0 |
| 20 | 70% | 0.00172541 | 0.00145048 | 15.9% | 0.85 | 11896.0 |
| 40 | 40% | 0.00157498 | 0.00110181 | 30.0% | 1.46 | 42056.0 |
| 40 | 70% | 0.000942463 | 0.000580837 | 38.4% | 1.52 | 42056.0 |
| 80 | 40% | 0.00173965 | 0.00088194 | 49.3% | 2.67 | 162608.0 |
| 80 | 70% | 0.000780217 | 0.000342779 | 56.1% | 2.60 | 162608.0 |

[Full results](results/rebuttal/scale/e3_scale_summary.csv)

### E4. Deterministic bounds

The deterministic bounds characterize how in-strength errors propagate to normalized weights and fused signals. To examine their relationship with observed errors, we evaluate the bounds in the 20 original synthetic scenarios, using the normalization denominator of each method. Table S4 shows that the weight-error bound and actual weight error both decrease in 16 scenarios. The fusion-error bound and actual fusion error also decrease in 16 scenarios each, with 13 joint decreases and six scenarios in which only one decreases. The stronger correspondence at the weight level is consistent with the direct dependence of normalized weights on in-strength, whereas signal fusion additionally depends on the node signals and their alignment with weight errors. Thus, the theoretical bounds explain the choice of in-strength as a calibration target, and the empirical results illustrate how weight errors and signal values jointly shape fusion fidelity.

Detailed metrics: [Table A4](REBUTTAL_EXPERIMENTS.md).

**Table S4. Changes in deterministic bounds and realized errors (E4).**

| Metric | Scenarios | Bound lower | Error lower | Both lower | Bound only | Error only | Neither |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E_w | 20 | 16 | 16 | 16 | 0 | 0 | 4 |
| E_x | 20 | 16 | 16 | 13 | 3 | 3 | 1 |

[Summary](results/rebuttal/bounds/e4_bound_summary.csv) · [Per-scenario results](results/rebuttal/bounds/e4_bound_scenarios.csv)

### E5. Comparison with direct predictors

We further assess the two-stage design against direct predictors whose hyperparameters are selected exclusively on development data. For each direct GNN objective, three configurations are evaluated through four-fold cross-validation grouped by graph and three predefined random initializations. Visible-Ridge provides an additional comparison using node signal descriptors and observed incoming and outgoing weight sums and edge counts, with 29 parameters for synthetic data and 17 for METR-LA. As shown in Table S5, ASGC reduces mean fusion error by 25.6%–65.7% relative to the selected direct GNNs and by 7.2%–38.2% relative to Visible-Ridge. Seven of eight graph-level 95% bootstrap confidence intervals for the GNN comparisons favor ASGC and exclude zero; all four intervals for Visible-Ridge include zero. These comparisons support the use of graph-derived structural information for downstream fusion, with stronger paired evidence against the tested direct GNNs than against Visible-Ridge.

Detailed metrics: [Tables A7–A9 and A15–A17](REBUTTAL_EXPERIMENTS.md).

**Table S5. Mean fused signal error against development-tuned direct predictors (E5).**

| Dataset | Observed | Raw-GAT | Direct-Strength | Direct-Weight | Visible-Ridge | ASGC |
| --- | --- | --- | --- | --- | --- | --- |
| Synthetic | 40% | 0.00694033 | 0.00866076 | 0.0130632 | 0.00776786 | 0.00578173 |
| Synthetic | 70% | 0.00314644 | 0.00383244 | 0.0059566 | 0.00461331 | 0.00285298 |
| METR-LA | 40% | 4.87849 | 6.50553 | 6.20794 | 3.13001 | 2.90451 |
| METR-LA | 70% | 2.81763 | 2.86904 | 5.77971 | 2.53028 | 1.98297 |

[Synthetic summary](results/rebuttal/followup/synthetic/e5_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e5_summary.csv) · [Synthetic paired results](results/rebuttal/followup/synthetic/e5_paired.csv) · [METR-LA paired results](results/rebuttal/followup/METR-LA/e5_paired.csv)

### E6. Calibration with limited reference data

The effectiveness of calibration with limited complete-reference supervision is assessed by varying the number of development graphs while keeping test graph estimates fixed. We use 25%, 50%, 75%, and 100% of the available development graphs, considering up to 12 distinct subsets at each fraction and reporting their mean and standard deviation. Table S6 shows that on METR-LA, a single complete reference graph suffices to reduce mean fusion error by 37.8% and 28.0% relative to Raw-GAT at 40% and 70% observation, respectively, when averaged across all one-graph subsets. On synthetic data, increasing the reference set from five to twenty graphs further reduces mean fusion error. These findings demonstrate the data efficiency of strength-guided calibration in the evaluated setting and illustrate the contribution of additional reference graphs to calibration on synthetic data.

Detailed metrics: [Tables A10 and A18](REBUTTAL_EXPERIMENTS.md).

**Table S6. Calibration performance across reference-data fractions (E6).**

| Dataset | Dev graphs | Fraction | 40% E_w | 40% E_x | 40% SD(E_x) | 70% E_w | 70% E_x | 70% SD(E_x) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic | 5 | 25% | 0.0872333 | 0.00627842 | 0.000377849 | 0.0551237 | 0.00335448 | 0.000467789 |
| Synthetic | 10 | 50% | 0.0843028 | 0.005849 | 0.000148183 | 0.0520048 | 0.00290566 | 0.000207303 |
| Synthetic | 15 | 75% | 0.0835256 | 0.00584713 | 9.48295e-05 | 0.0507149 | 0.00286616 | 6.69347e-05 |
| Synthetic | 20 | 100% | 0.0828693 | 0.00578173 | N/A | 0.0507672 | 0.00285298 | N/A |
| METR-LA | 1 | 25% | 0.389015 | 3.03647 | 0.217489 | 0.259968 | 2.02893 | 0.177349 |
| METR-LA | 2 | 50% | 0.38125 | 2.88528 | 0.130013 | 0.255099 | 1.95424 | 0.0720893 |
| METR-LA | 3 | 75% | 0.381438 | 2.89781 | 0.129329 | 0.256232 | 1.9705 | 0.0510496 |
| METR-LA | 4 | 100% | 0.382013 | 2.90451 | N/A | 0.257327 | 1.98297 | N/A |

[Synthetic summary](results/rebuttal/followup/synthetic/e6_summary.csv) · [METR-LA summary](results/rebuttal/followup/METR-LA/e6_summary.csv)

### E7. Applicability across graph completion methods

The relationship between in-strength and fusion follows from the fusion operator, providing a basis for applying calibration to different graph completion methods. We examine GAT, low-rank completion, NodeMean, and GlobalMean, learning a calibrator from the development graphs estimated by each method. As shown in Table S7, with the completed adjacency preserved, calibration reduces mean fusion error in 14 of 16 settings, including every comparison for GAT, low-rank completion, and NodeMean, as well as GlobalMean at 40% observation on both datasets. For GlobalMean at 70% observation, fusion error increases by approximately 1.8% on both datasets. The results demonstrate that in-strength refinement can benefit downstream fusion across learning-based, low-rank, and averaging-based graph completion methods, with the magnitude and direction of the effect depending on the estimator and observation ratio.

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

To examine the applicability of calibration under different observation patterns, we evaluate 180 synthetic masks covering uniform, target-biased, and block missingness at three observation ratios. ASGC uses the calibrator learned under uniform missingness. The direct GNNs retain the E5 hyperparameters and are trained either on the corresponding missingness pattern or on uniform missingness alone; both training conditions share the same model for the uniform pattern. As shown in Table S8, ASGC achieves lower mean fusion error than both direct GNNs in all nine pattern–observation-ratio settings under either training regime. Compared with Raw-GAT, calibration reduces mean fusion error in six settings, while the error increases under target-biased missingness at 40% observation and block missingness at 40% and 55% observation. The results illustrate the transferability of the learned calibration across observation patterns relative to the tested direct predictors, while the comparison with Raw-GAT reveals how the distribution of observed edges influences the attainable fusion gains.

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

We examine the relationship between ridge regularization and the accuracy of fusion-weight estimation by evaluating seven penalty values through graph-grouped development cross-validation. Feature standardization is estimated from the training graphs within each fold. As shown in Table S9, among the evaluated values, the original choices of $\lambda=1$ for synthetic data and $\lambda=100$ for METR-LA minimize development weight error, while the lowest development fusion error on METR-LA occurs at $\lambda=10$. This difference is consistent with the distinction between structural estimation and signal fusion: normalized weights depend on the graph, whereas fusion error additionally depends on the signals being aggregated. The results therefore support the original regularization choices in relation to the fusion-weight estimation objective.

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

### AggregateBasic correction and profiles

The feature ablation examines how the eight structural statistics contribute to fusion-weight estimation. The original AggregateBasic experiment uses four statistics—the observed and predicted missing incoming weight sums and their respective edge counts—with graph-wide projection, whereas the manuscript describes three statistics: preliminary in-strength and the two weight sums. Under the common node-wise feasible projection in Table S10, the complete eight-feature representation achieves the lowest mean weight and fusion errors. The improvement supports the joint use of these statistics to characterize in-strength and estimate fusion weights. The five synthetic signal profiles represent different forms of signal heterogeneity: a baseline without offsets, moderate and severe balanced two-camp profiles (offset coefficients ±1.75 and ±3.0), a minority-outlier profile (approximately 20% of nodes, coefficient −3.25 with a compensating majority offset), and a three-camp profile (independent templates scaled by 2.25). Offsets are applied in preference-logit space using column-centered templates normalized by their maximum absolute entries, followed by the inverse transformation, missing-signal imputation, and normalization.

Detailed metrics: [Table A2](REBUTTAL_EXPERIMENTS.md).

**Table S10. Feature ablation under historical and node-wise projection.**

| Method | Projection | E_w | E_x |
| --- | --- | --- | --- |
| AggregateFull | historical-graph-wide | 0.0689046 | 0.00443089 |
| AggregateFull | paper-node-wise | 0.0688947 | 0.00442891 |
| BiasOnly | historical-graph-wide | 0.0812172 | 0.00546932 |
| BiasOnly | paper-node-wise | 0.0813446 | 0.00545375 |
| historical-four | historical-graph-wide | 0.0715377 | 0.00496316 |
| historical-four | paper-node-wise | 0.0716763 | 0.00497308 |
| paper-three | historical-graph-wide | 0.0817384 | 0.00549046 |
| paper-three | paper-node-wise | 0.0817778 | 0.00549083 |

[Full ablation](results/rebuttal/aggregate/aggregate_basic_summary.csv) · [Per-scenario data](results/rebuttal/aggregate/aggregate_basic_scenarios.csv)

## Data and reproducibility

Full-precision metrics, standard deviations, graph-level paired intervals, and unadjusted sign-flip tests are available in [results/rebuttal/](results/rebuttal/). Masks and seeds are averaged within graphs before inference; bootstrap intervals use 5,000 graph-level resamples. E1/E2 descriptive standard deviations are scenario-level. The [reproduction notes](docs/REBUTTAL_REPRODUCTION.md) specify the experimental inputs and commands. Synthetic replay uses deposited completion caches; METR-LA requires separately obtained raw data, and historical GAT retraining and E3 regeneration require the historical projects. From the repository root, the saved statistics and tests can be checked using `python -m scripts.audit_rebuttal_results` and `python -m pytest -q`. Reruns should use fresh output directories.
