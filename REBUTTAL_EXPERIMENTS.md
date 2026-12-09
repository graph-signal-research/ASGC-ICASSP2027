# Supplementary Experimental Results and Analysis

*Aggregation-Aware Strength-Guided Calibration for Information Fusion over Incomplete Directed Graphs*

## Experimental protocol and evaluation metrics

This supplementary material presents the experimental protocols, comparative results, and statistical analyses supporting the theoretical and methodological contributions of ASGC. The experiments examine the value of graph-derived structural information for signal fusion, the effectiveness of strength-guided calibration, and its applicability across graph sizes, graph completion methods, missingness patterns, and levels of reference supervision. The [response to reviewers](REBUTTAL.md) discusses the relevance of these findings to the reviewers' questions. Table A1 defines the common comparison methods.

The synthetic evaluation comprises 20 development graphs and 20 independently generated held-out test graphs, with 10 test graphs at each observation ratio (40% and 70%). Each graph contains 10 nodes, 90 directed candidate edges excluding self-loops, and a 6 × 4 signal at each node. For METR-LA, four development groups and six test groups each comprise 20 sensors, with mutually disjoint sensor sets and 380 directed candidate edges per group. Two observation masks per ratio yield 16 development scenarios and 24 test scenarios. Within each mask repetition, the 40% observed edge set is a subset of the 70% observed edge set. Node descriptors and imputation statistics are derived from the first 70% of the signal series, while fusion is evaluated on 12-step windows ending within the subsequent 10%. The remaining observations are not used in this evaluation.

To ensure comparable evaluation, all methods within a given dataset and condition share the test graphs, observation masks, signal preprocessing, reference quantities, and metrics. Following the original protocol, the graph-specific GAT fitted to a test graph uses observed training edges for supervision and held-out observed edges for early stopping. Hidden edge labels are excluded from training and prediction. Complete reference labels for direct prediction and calibration are drawn exclusively from development graphs. In E8, reference in-strengths determine the target-biased missingness distribution during benchmark construction; the direct predictors receive only the resulting observed graph and node features.

Evaluation uses absolute errors in in-strength (E<sub>c</sub>), normalized fusion weights (E<sub>w</sub>), and fused signals (E<sub>x</sub>), together with MAE over hidden candidate edges. The fused signal error is the channel-weighted L1 error for synthetic graphs and the mean temporal-window L2 error for METR-LA. Direct-Weight estimates normalized weights without identifying an in-strength vector, and direct predictors do not return edge-level estimates for evaluation. The corresponding metrics are therefore marked N/A. Lower values indicate better performance.

## E1 and E2. Direct prediction and calibration across graph completion methods

The corresponding results are reported in Tables A5–A6 and A13–A14; Table A1 defines the comparison methods.

E1 examines whether graph-derived structural statistics provide an effective representation for estimating fusion weights, while E2 investigates whether strength-guided calibration can improve fusion when applied to low-rank graph completion. The following methods distinguish the contributions of the initial graph estimate, the feature representation, and the calibration formulation.

**Table A1. Definitions of comparison methods.**

| Method | Definition |
| --- | --- |
| GlobalMean | Fill missing edges with the graph-wide observed mean, then sum and normalize. |
| NodeMean | Fill missing edges with the target's observed incoming mean, falling back to the graph-wide mean when no incoming edge is observed. |
| Raw-GAT | Complete edges with the frozen GAT protocol and compute strengths directly from the completed adjacency. |
| ASGC | Extract eight statistics from observed incoming edges and predictions on missing incoming edges. Standardize on development graphs, fit a ridge model to the incoming-strength residual, add the correction, project onto the node-wise feasible interval, and normalize. |
| Direct-Same-Features | Fit absolute incoming strength with the same eight features, development fit, regularization and projection as ASGC. |
| Direct-Strength | Apply a directed weighted message-passing model to signal descriptors, the observed adjacency and visible degree/mass statistics. Its node head predicts the unobserved contribution within the feasible strength interval. |
| Direct-Weight | Use the same family of observed-graph encoders and predict normalized weights through a softmax node head. |
| LowRank | Apply 60 iterations of rank-at-most-three SVD completion with a 0.1 singular-value threshold, reapplying the observed entries and zero diagonal at each iteration and clipping to [0,1]. |
| LowRank+ASGC | Fit ASGC on development LowRank completions and apply it to the corresponding test completions. |

The eight statistics in Eq. (9) comprise preliminary in-strength, observed incoming mass, predicted missing incoming mass, observed and missing counts, observed and predicted missing means, and the population standard deviation of predicted missing incoming weights. Means and standard deviations of empty sets are defined as zero. In Eq. (10), the ridge regression target is the difference between reference and preliminary in-strength. Each calibrated in-strength is projected onto the interval from the observed incoming mass to that mass plus the number of missing candidate edges. The normalization in Eq. (11) uses an offset of 0.01. The ridge penalties adopted in the original experiments are 1 for synthetic graphs and 100 for METR-LA.

For E1, each direct GNN is fitted with one initialization and 150 Adam epochs, a learning rate of 0.005, and weight decay of 0.0001. Each direct model has 457 parameters for synthetic graphs and 3,331 for METR-LA, compared with 3,475 for the METR-LA Raw-GAT. The parameter count of the original synthetic GAT is unavailable. Each ridge model estimates eight coefficients and an intercept; the mean-based methods require no globally fitted parameters. The direct GNNs and the edge-estimating GAT differ in their supervision objectives and training configurations. E5 extends this initial comparison using development-set model selection and multiple random initializations; the feature ablation in Table A2 separately examines the feature set under a common projection.

Across the four dataset–observation-ratio settings, ASGC yields lower mean fusion error than the tested graph-based direct GNNs. Absolute in-strength regression using the same eight features gives slightly lower mean fusion errors than residual calibration; their relative performance remains statistically unresolved. On METR-LA, GlobalMean also gives lower mean fusion error than ASGC at both observation ratios, with paired bootstrap intervals including zero. These comparisons support the shared graph-derived representation. E2 examines its applicability beyond GAT: calibration of low-rank completion reduces mean in-strength, fusion-weight, and fused signal errors in all four settings while preserving edge MAE.

## E3 and E4. Graph-size scalability and deterministic error bounds

Tables A3 and A4 report the graph-size and deterministic-bound analyses, respectively.

E3 evaluates calibration across graph sizes of 10, 20, 40, and 80 nodes. At each size, independent development and test graphs are generated using the original graph and signal families, with two replicates of each of the five signal profiles and masks at both observation ratios. Development and test graphs have the same number of nodes. The common DenseGAT protocol uses 24-dimensional signal descriptors and a maximum of 60 training epochs. The 10-node condition thus follows the E3 protocol, which is distinct from the original Table 1 experiment. Total evaluation time comprises test data preparation, GAT estimation, calibration, and metric evaluation; estimation of the ridge coefficients on development graphs is excluded. Calibration time covers feature extraction, regression, and projection, with two warm-up runs and ten timed repetitions per scenario. The reported calibration time is the mean of the scenario-level medians measured on a single-threaded CPU.

The results show lower mean fusion error in seven of eight graph-size and observation-ratio settings, with a small increase in the 10-node, 70% condition. For 80-node synthetic graphs, calibration reduces mean fusion error by 49.3% and 56.1% at the two observation ratios, while taking approximately 2.63 ms on average. These results demonstrate that the fusion benefits of strength-guided calibration extend to larger graphs within the investigated synthetic setting.

The computational complexity follows from the target-wise feature construction. For N nodes and E candidate edges, feature construction requires O(E) operations given the candidate entries and their observation mask. With a fixed feature dimension of eight, regression, projection, and normalization require O(N) operations. Target-wise accumulation of statistical moments requires O(N) auxiliary space; the dense NumPy implementation requires O(N<sup>2</sup>) auxiliary space for masks and intermediate matrices. The reported peak memory measures incremental allocations during feature construction, excluding pre-existing arrays and PyTorch allocations. It therefore quantifies feature-construction memory rather than total model memory.

E4 examines the relationship between deterministic bounds and realized errors using 20 paired scenarios from Fig. 3 and the bounds in Eq. (12). For each method, the normalization denominator is recomputed as the maximum of the reference and estimated shifted total strengths. Consequently, the bound depends jointly on the in-strength error and this denominator. Both the weight-error bound and the realized weight error decrease in 16 of 20 scenarios. The fused signal bound and realized signal error each decrease in 16 scenarios: both decrease in 13 scenarios, only one decreases in six, and neither decreases in one. The deterministic bounds quantify worst-case deviations, whereas the paired comparisons measure realized errors. A decrease in the bound alone does not guarantee a decrease in realized fused signal error because the latter also depends on the node signals and their alignment with the weight errors. The reference target is the fused signal of the complete graph under the specified operator; external forecasting or estimation tasks require separate evaluation.

## E5–E9. Direct prediction, reference-data efficiency, and applicability

### E5. Comparison with direct predictors

Tables A7–A9 and A15–A17 report prediction accuracy, training configurations, and variation across initializations.

E5 assesses direct prediction under development-set model selection by evaluating three predefined initializations (2026120211–2026120213) and three configurations for each dataset and direct GNN objective in four graph-grouped development folds. Model selection minimizes the mean held-out fusion-weight error (E<sub>w</sub>), averaged across graphs and initializations. With the selected configuration, all three initializations are fitted on the full development set and evaluated on the independent test graphs. Visible-Ridge additionally examines direct strength estimation from signal descriptors and observed incoming and outgoing sums and counts. It uses development-fitted standardization, a ridge penalty of 1, and the strength projection, with 29 parameters for synthetic graphs and 17 for METR-LA. All model and initialization choices are determined independently of test performance. The selected training configurations and their results are reported in Tables A7–A9 and A15–A17; the associated numerical data include validation scores for all configurations.

ASGC reduces mean fusion error by 25.6%–65.7% relative to the tested direct GNNs across the four dataset–observation-ratio settings. Visible-Ridge likewise has higher mean fusion error than ASGC in all four settings, although the paired intervals for this comparison include zero. In conjunction with the feature-matched comparison in E1, these results support the use of graph-derived structural information for downstream fusion while retaining the completed adjacency.

### E6. Calibration with limited reference data

Tables A10 and A18 report results across reference-data fractions.

E6 investigates the amount of complete reference information needed to estimate the calibration model. Calibration uses 25%, 50%, 75%, or 100% of the development graphs, with the test graphs and completed adjacencies held constant. Synthetic subsets contain 5, 10, 15, or 20 graphs, while METR-LA subsets contain 1, 2, 3, or 4 sensor groups, corresponding to 4, 8, 12, or 16 development scenarios. All subsets are evaluated when at most 12 exist; otherwise, 12 distinct subsets are selected using predefined random seeds. The reported standard deviation measures variation across subsets at a given fraction, with a single fit at 100%.

For METR-LA, calibration with one complete reference development graph reduces mean fusion error by 28.0%–37.8% relative to Raw-GAT, averaged over all one-graph subsets. At both observation ratios, the mean fusion error at 50% is slightly lower than at 100%. The results characterize calibration with limited complete reference information under the representative-development-graph assumption in Section 3.3, with performance depending on the amount and composition of the reference data.

### E7. Applicability across graph completion methods

Tables A11 and A19 report the corresponding calibration results.

E7 evaluates the same strength-guided calibration principle across GAT, low-rank, NodeMean, and GlobalMean completions. GlobalMean+ASGC and NodeMean+ASGC each use a calibration model fitted to their corresponding development completions. The GAT and low-rank comparisons use the estimates from E1 and E2, respectively. This design isolates the effect of refining in-strength while preserving each method's edge predictions.

Mean fusion error decreases in 14 of the 16 settings, with improvements in all four conditions for GAT, low-rank, and NodeMean completion. For GlobalMean, calibration improves fusion at 40% observation but increases mean fusion error at 70% on both datasets. The results demonstrate the applicability of aggregation-aware calibration across different families of graph completion methods, while the variation across settings illustrates the influence of the initial structural estimates on the resulting fusion performance.

### E8. Transfer across missingness patterns

Table A21 reports results across the three missingness patterns.

E8 investigates performance under uniform, target-biased, and block missingness at observation ratios of 40%, 55%, and 70%, using the original 20 robustness graphs. Target-biased deletion weights each target by its reference in-strength plus a small offset. Block deletion assigns weight four to incoming edges at three randomly selected targets and weight one elsewhere. All comparisons use the same 180 original test masks and GAT predictions. The direct predictors use their E5 synthetic configurations and three initializations under two training regimes: development masks drawn from the same missingness pattern as the test masks, or exclusively uniform development masks. The original Raw-GAT estimates and ASGC calibration fitted under uniform development missingness remain fixed across these comparisons.

ASGC yields lower mean fusion error than both tested direct predictors in all nine pattern–observation-ratio settings under either direct-predictor training regime. Compared with Raw-GAT, ASGC reduces mean fusion error in six settings; the three increases occur under block missingness at 40% and 55% and target-biased missingness at 40%. These comparisons characterize transfer across observation patterns relative to both direct prediction and the initial graph estimate.

### E9. Regularization sensitivity

Tables A12 and A20 report development-set regularization sensitivity.

E9 evaluates ridge penalties of 0.01, 0.1, 1, 10, 100, 1000, and 10000 using graph-grouped development folds, with feature standardization fitted independently within each fold. The minimum mean development fusion-weight error occurs at the penalties adopted in the original experiments (1 for synthetic data and 100 for METR-LA), whereas the METR-LA mean development fusion error is minimized at 10. All test configurations remain unchanged. This analysis substantiates the development-set selection of the regularization parameter for fusion-weight estimation and illustrates the distinction between optimizing fusion weights and the resulting fused signals.

## Feature ablation and signal profiles

Table A2 reports the feature ablation.

The AggregateBasic comparison clarifies the feature definition used in the original ablation. The original ablation uses four statistics: observed incoming mass, predicted missing incoming mass, observed count, and missing count. The manuscript description lists preliminary in-strength and the two mass terms. Under identical five-fold validation and the original graph-wide projection, the four-feature formulation yields E<sub>w</sub>=0.071538, compared with 0.081738 for the labeled three-feature formulation. Using the node-wise feasible projection of the submitted main method, the respective values are 0.071676 and 0.081778. Under this common projection, the complete eight-feature representation achieves the lowest mean fusion-weight and fused signal errors in the ablation table. These comparisons support the contribution of the full feature representation to fusion estimation. The original AggregateBasic row corresponds to the four-feature implementation with whole-graph projection; the submitted main method and its original experimental results are unchanged.

The five synthetic signal profiles characterize different forms of heterogeneity in preference-logit space. Each template column is centered and normalized by its maximum absolute amplitude. The baseline introduces no offset, while the moderate and severe two-camp profiles divide nodes into balanced camps and use opposite offsets of ±1.75 and ±3.0 times a shared template, respectively. The minority-outlier profile assigns approximately 20% of the nodes to a minority camp, applying coefficients of −1 to minority nodes and the minority-to-majority count ratio to majority nodes, scaled by 3.25 times a shared template. The three-camp profile assigns nodes according to permuted ranks modulo three and applies an offset of 2.25 times a separately generated template for each camp. The inverse transform is applied before signal missingness, imputation, and normalization, following the original protocol.

## Statistical analysis and scope of the evidence

Paired contrasts are defined as the candidate method minus its reference. Observation masks and initializations are averaged within each graph before paired inference. The 95% confidence intervals are based on 5,000 graph-level bootstrap resamples. The two-sided sign-flip tests enumerate all sign assignments for smaller groups and use 10,000 Monte Carlo permutations for the 20-graph E8 groups. The contrasts are exploratory and unadjusted for multiple comparisons; intervals containing zero indicate that the corresponding differences remain statistically unresolved, rather than establishing equivalence. Graph-level standard deviations and variation across initializations or reference subsets are reported separately. For E1 and E2, descriptive standard deviations are computed across scenarios, whereas inference is performed at the graph level.

The experimental evidence covers one synthetic generator family and one real network with six test groups. The supplementary METR-LA evaluation follows the original protocol. Minor numerical differences arise relative to the original experiments, whose reported values remain unchanged. The conclusions characterize empirical performance under the evaluated graph families, direct predictors, completion methods, and missingness patterns. The deterministic bounds and empirical comparisons play complementary roles in establishing the mathematical rationale and observed effectiveness of calibration.

## Reproducibility and detailed results

The [Reproducibility Guide](docs/REBUTTAL_REPRODUCTION.md) specifies the experimental inputs, software dependencies, commands, and scope of independent reproduction. For provenance, the original submission corresponds to the following Git commit:

- b240974853719fe3a8b4e03863081898f3ce6ab0

For independent reproduction, synthetic experiments use the provided graph completion estimates. METR-LA requires separately obtained raw data; retraining the original GAT models and regenerating E3 graphs requires the original experimental projects. The saved numerical results and tests can be verified from the repository root using `python -m scripts.audit_rebuttal_results` and `python -m pytest -q`. Repeated experiments should use separate output directories.

The tables below present the complete aggregate results. Tables A1–A21 provide detailed definitions, metrics, and training information; the corresponding summary results appear in Tables S1–S10 of the [response to reviewers](REBUTTAL.md). The associated numerical data provide full-precision aggregate values and, where applicable, descriptive standard deviations, training configurations, and paired contrasts with confidence intervals and p-values. Full-precision per-scenario results are also available in the corresponding results directories. Bold and underline mark the lowest and second-lowest distinct errors within each comparable setting. Exact ties share a rank. Groups without a distinct comparison are left unmarked. The marks describe mean errors only and carry no significance designation. E<sub>x</sub> denotes synthetic fused-signal error. E<sub>x,2</sub><sup>METR</sup> denotes mean per-window temporal ℓ<sub>2</sub> fused-signal deviation on METR-LA.

## Detailed experimental tables

### Feature ablation: AggregateBasic and AggregateFull

[Full-precision results (CSV)](results/rebuttal/aggregate/aggregate_basic_summary.csv)

**Table A2. Feature ablation: AggregateBasic and AggregateFull.**

| Method | Projection | E<sub>w</sub> | E<sub>x</sub> |
| --- | --- | ---: | ---: |
| AggregateFull | historical-graph-wide | **0.0689** | **0.00443** |
| AggregateFull | paper-node-wise | **0.0689** | **0.00443** |
| BiasOnly | historical-graph-wide | 0.0812 | 0.00547 |
| BiasOnly | paper-node-wise | 0.0813 | 0.00545 |
| historical-four | historical-graph-wide | 0̲.̲0̲7̲1̲5̲ | 0̲.̲0̲0̲4̲9̲6̲ |
| historical-four | paper-node-wise | 0̲.̲0̲7̲1̲7̲ | 0̲.̲0̲0̲4̲9̲7̲ |
| paper-three | historical-graph-wide | 0.0817 | 0.00549 |
| paper-three | paper-node-wise | 0.0818 | 0.00549 |

### E3. Graph-size scalability and computational time

[Full-precision results (CSV)](results/rebuttal/scale/e3_scale_summary.csv)

**Table A3. E3. Graph-size scalability and computational time.**

| Nodes | Candidate edges | Observation | Method | E<sub>c</sub> | E<sub>w</sub> | E<sub>x</sub> | Missing-edge MAE | GAT time (s) | Calibration time (s) | Total time (s) | Peak traced feature memory (bytes) |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 90 | 40% | ASGC | **4.1906** | **0.0929** | **0.0069** | 0.1526 | 0.1708 | 0.0006 | 0.1930 | 5653 |
| 10 | 90 | 40% | Raw-GAT | 4̲.̲7̲4̲7̲2̲ | 0̲.̲1̲0̲4̲6̲ | 0̲.̲0̲0̲8̲5̲ | 0.1526 | 0.1708 | N/A | N/A | N/A |
| 10 | 90 | 70% | ASGC | **2.3807** | **0.0530** | 0̲.̲0̲0̲4̲5̲ | 0.1527 | 0.1735 | 0.0006 | 0.1955 | 5653 |
| 10 | 90 | 70% | Raw-GAT | 2̲.̲8̲9̲7̲2̲ | 0̲.̲0̲6̲0̲3̲ | **0.0043** | 0.1527 | 0.1735 | N/A | N/A | N/A |
| 20 | 380 | 40% | ASGC | **13.4940** | **0.0679** | **0.0030** | 0.1591 | 0.2106 | 0.0009 | 0.2347 | 11896 |
| 20 | 380 | 40% | Raw-GAT | 1̲7̲.̲5̲9̲3̲9̲ | 0̲.̲0̲8̲2̲3̲ | 0̲.̲0̲0̲3̲2̲ | 0.1591 | 0.2106 | N/A | N/A | N/A |
| 20 | 380 | 70% | ASGC | **7.5585** | **0.0383** | **0.0015** | 0.1540 | 0.2275 | 0.0009 | 0.2521 | 11896 |
| 20 | 380 | 70% | Raw-GAT | 8̲.̲8̲7̲3̲8̲ | 0̲.̲0̲4̲5̲6̲ | 0̲.̲0̲0̲1̲7̲ | 0.1540 | 0.2275 | N/A | N/A | N/A |
| 40 | 1560 | 40% | ASGC | **39.1127** | **0.0493** | **0.0011** | 0.1515 | 0.3565 | 0.0015 | 0.3885 | 42056 |
| 40 | 1560 | 40% | Raw-GAT | 6̲7̲.̲2̲2̲8̲7̲ | 0̲.̲0̲8̲6̲2̲ | 0̲.̲0̲0̲1̲6̲ | 0.1515 | 0.3565 | N/A | N/A | N/A |
| 40 | 1560 | 70% | ASGC | **21.9655** | **0.0278** | **0.0006** | 0.1543 | 0.3858 | 0.0015 | 0.4167 | 42056 |
| 40 | 1560 | 70% | Raw-GAT | 3̲6̲.̲7̲5̲3̲7̲ | 0̲.̲0̲4̲7̲0̲ | 0̲.̲0̲0̲0̲9̲ | 0.1543 | 0.3858 | N/A | N/A | N/A |
| 80 | 6320 | 40% | ASGC | **115.8120** | **0.0356** | **0.0009** | 0.1588 | 0.7522 | 0.0027 | 0.7995 | 162608 |
| 80 | 6320 | 40% | Raw-GAT | 2̲6̲4̲.̲4̲7̲6̲5̲ | 0̲.̲0̲8̲0̲9̲ | 0̲.̲0̲0̲1̲7̲ | 0.1588 | 0.7522 | N/A | N/A | N/A |
| 80 | 6320 | 70% | ASGC | **63.9999** | **0.0197** | **0.0003** | 0.1573 | 0.8640 | 0.0026 | 0.9114 | 162608 |
| 80 | 6320 | 70% | Raw-GAT | 1̲3̲4̲.̲0̲2̲5̲6̲ | 0̲.̲0̲4̲1̲7̲ | 0̲.̲0̲0̲0̲8̲ | 0.1573 | 0.8640 | N/A | N/A | N/A |

### E4. Deterministic bounds and realized errors

[Full-precision results (CSV)](results/rebuttal/bounds/e4_bound_summary.csv)

**Table A4. E4. Deterministic bounds and realized errors.**

| Bound | Error | Scenarios | Tighter bound | Lower error | Both lower | Bound only | Error only | Neither lower | Mean change in bound | Mean change in error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B<sub>w</sub> | E<sub>w</sub> | 20 | 16 | 16 | 16 | 0 | 0 | 4 | -0.0292 | -0.0108 |
| B<sub>x</sub> | E<sub>x</sub> | 20 | 16 | 16 | 13 | 3 | 3 | 1 | -0.0045 | -0.0007 |

### E1. Direct prediction (synthetic graphs)

[Full-precision results (CSV)](results/rebuttal/synthetic/e1_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/synthetic/e1_paired.csv) · [Scenario-level SD](results/rebuttal/synthetic/e1_sd.csv)

**Table A5. E1. Direct prediction (synthetic graphs).**

| Dataset | Observation | Method | E<sub>c</sub> | E<sub>w</sub> | E<sub>x</sub> | Missing-edge MAE |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| synthetic | 40% | ASGC | **3.7359** | **0.0829** | 0̲.̲0̲0̲5̲7̲8̲1̲7̲ | 0̲.̲1̲5̲6̲3̲ |
| synthetic | 40% | Direct-Same-Features | 3̲.̲7̲3̲8̲5̲ | 0̲.̲0̲8̲3̲0̲ | **0.0057700** | N/A |
| synthetic | 40% | Direct-Strength | 6.4233 | 0.1170 | 0.0101195 | N/A |
| synthetic | 40% | Direct-Weight | N/A | 0.1272 | 0.0093713 | N/A |
| synthetic | 40% | GlobalMean | 4.5910 | 0.0960 | 0.0066138 | **0.1553** |
| synthetic | 40% | NodeMean | 5.1973 | 0.1154 | 0.0075197 | 0.1572 |
| synthetic | 40% | Raw-GAT | 4.6791 | 0.0998 | 0.0069403 | 0̲.̲1̲5̲6̲3̲ |
| synthetic | 70% | ASGC | **2.4536** | 0̲.̲0̲5̲0̲8̲ | 0̲.̲0̲0̲2̲8̲5̲3̲0̲ | 0.1498 |
| synthetic | 70% | Direct-Same-Features | 2̲.̲4̲5̲6̲5̲ | **0.0507** | **0.0028275** | N/A |
| synthetic | 70% | Direct-Strength | 3.9290 | 0.0695 | 0.0059137 | N/A |
| synthetic | 70% | Direct-Weight | N/A | 0.0718 | 0.0055428 | N/A |
| synthetic | 70% | GlobalMean | 2.7171 | 0.0571 | 0.0031459 | 0̲.̲1̲4̲4̲1̲ |
| synthetic | 70% | NodeMean | 2.6194 | 0.0568 | 0.0035633 | **0.1415** |
| synthetic | 70% | Raw-GAT | 2.8062 | 0.0557 | 0.0031464 | 0.1498 |

### E2. Low-rank graph completion (synthetic graphs)

[Full-precision results (CSV)](results/rebuttal/synthetic/e2_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/synthetic/e2_paired.csv) · [Scenario-level SD](results/rebuttal/synthetic/e2_sd.csv)

**Table A6. E2. Low-rank graph completion (synthetic graphs).**

| Dataset | Observation | Method | E<sub>c</sub> | E<sub>w</sub> | E<sub>x</sub> | Missing-edge MAE |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| synthetic | 40% | LowRank | 1̲3̲.̲2̲1̲8̲6̲ | 0̲.̲1̲9̲9̲2̲ | 0̲.̲0̲1̲0̲1̲ | 0.2991 |
| synthetic | 40% | LowRank+ASGC | **3.7896** | **0.0838** | **0.0056** | 0.2991 |
| synthetic | 70% | LowRank | 5̲.̲9̲4̲2̲6̲ | 0̲.̲1̲1̲1̲4̲ | 0̲.̲0̲0̲7̲5̲ | 0.2694 |
| synthetic | 70% | LowRank+ASGC | **2.4819** | **0.0514** | **0.0029** | 0.2694 |

### E5. Prediction accuracy (synthetic graphs)

[Full-precision results (CSV)](results/rebuttal/followup/synthetic/e5_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/followup/synthetic/e5_paired.csv)

**Table A7. E5. Prediction accuracy (synthetic graphs).**

| Dataset | Observation | Method | Mean E<sub>c</sub> | SD of E<sub>c</sub> | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x</sub> | SD of E<sub>x</sub> | Mean missing-edge MAE | Missing-edge MAE SD |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic | 40% | ASGC | **3.7359** | 0.9257 | **0.0829** | 0.0268 | **0.0058** | 0.0058 | 0.1563 | 0.0203 |
| synthetic | 40% | Direct-Strength | 5.0689 | 1.4326 | 0.0973 | 0.0298 | 0.0087 | 0.0070 | N/A | N/A |
| synthetic | 40% | Direct-Weight | N/A | N/A | 0.1402 | 0.0436 | 0.0131 | 0.0131 | N/A | N/A |
| synthetic | 40% | Raw-GAT | 4.6791 | 1.1499 | 0.0998 | 0.0290 | 0̲.̲0̲0̲6̲9̲ | 0.0059 | 0.1563 | 0.0203 |
| synthetic | 40% | Visible-Ridge | 4̲.̲3̲0̲6̲9̲ | 1.0814 | 0̲.̲0̲8̲9̲2̲ | 0.0312 | 0.0078 | 0.0069 | N/A | N/A |
| synthetic | 70% | ASGC | **2.4536** | 0.7668 | **0.0508** | 0.0143 | **0.0029** | 0.0018 | 0.1498 | 0.0198 |
| synthetic | 70% | Direct-Strength | 3.1201 | 0.7285 | 0.0595 | 0.0126 | 0.0038 | 0.0027 | N/A | N/A |
| synthetic | 70% | Direct-Weight | N/A | N/A | 0.0780 | 0.0210 | 0.0060 | 0.0042 | N/A | N/A |
| synthetic | 70% | Raw-GAT | 2̲.̲8̲0̲6̲2̲ | 0.9198 | 0̲.̲0̲5̲5̲7̲ | 0.0170 | 0̲.̲0̲0̲3̲1̲ | 0.0017 | 0.1498 | 0.0198 |
| synthetic | 70% | Visible-Ridge | 3.1765 | 0.7930 | 0.0638 | 0.0117 | 0.0046 | 0.0047 | N/A | N/A |

### E5. Training configurations and computational time (synthetic graphs)

[Full-precision results (CSV)](results/rebuttal/followup/synthetic/e5_budget.csv)

**Table A8. E5. Training configurations and computational time (synthetic graphs).**

| Dataset | Method | Random seed | Configuration | Trainable parameters | Training time (s) | Training loss | Hidden width | Training epochs | Learning rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic | Direct-Strength | 2.0261202e+09 | 0 | 457 | 1.5311 | 0.2806 | 8 | 80 | 0.005 |
| synthetic | Direct-Strength | 2.0261202e+09 | 0 | 457 | 1.2932 | 0.2825 | 8 | 80 | 0.005 |
| synthetic | Direct-Strength | 2.0261202e+09 | 0 | 457 | 1.1850 | 0.2791 | 8 | 80 | 0.005 |
| synthetic | Direct-Weight | 2.0261202e+09 | 1 | 457 | 8.6488 | 0.0033 | 8 | 150 | 0.005 |
| synthetic | Direct-Weight | 2.0261202e+09 | 1 | 457 | 10.2441 | 0.0036 | 8 | 150 | 0.005 |
| synthetic | Direct-Weight | 2.0261202e+09 | 1 | 457 | 7.1751 | 0.0035 | 8 | 150 | 0.005 |
| synthetic | Visible-Ridge | N/A | N/A | 29 | N/A | N/A | N/A | N/A | N/A |

### E5. Variation across initializations (synthetic graphs)

[Full-precision results (CSV)](results/rebuttal/followup/synthetic/e5_seed_sd.csv)

**Table A9. E5. Variation across initializations (synthetic graphs).**

| Dataset | Observation | Method | Across-seed SD of E<sub>c</sub> | Across-seed SD of E<sub>w</sub> | Across-seed SD of E<sub>x</sub> |
| --- | ---: | --- | ---: | ---: | ---: |
| synthetic | 40% | Direct-Strength | 0.1096 | 0.0015 | 0.0005 |
| synthetic | 40% | Direct-Weight | N/A | 0.0062 | 0.0034 |
| synthetic | 40% | Visible-Ridge | N/A | N/A | N/A |
| synthetic | 70% | Direct-Strength | 0.1272 | 0.0018 | 0.0003 |
| synthetic | 70% | Direct-Weight | N/A | 0.0013 | 0.0004 |
| synthetic | 70% | Visible-Ridge | N/A | N/A | N/A |

### E6. Reference-data sensitivity (synthetic graphs)

[Full-precision results (CSV)](results/rebuttal/followup/synthetic/e6_summary.csv)

**Table A10. E6. Reference-data sensitivity (synthetic graphs).**

| Dataset | Development fraction | Observation | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x</sub> | SD of E<sub>x</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic | 25% | 40% | 0.0872 | 0.0026 | 0.006278 | 0.0004 |
| synthetic | 25% | 70% | 0.0551 | 0.0039 | 0.003354 | 0.0005 |
| synthetic | 50% | 40% | 0.0843 | 0.0019 | 0.005849 | 0.0001 |
| synthetic | 50% | 70% | 0.0520 | 0.0013 | 0.002906 | 0.0002 |
| synthetic | 75% | 40% | 0̲.̲0̲8̲3̲5̲ | 0.0012 | 0̲.̲0̲0̲5̲8̲4̲7̲ | 0.0001 |
| synthetic | 75% | 70% | **0.0507** | 0.0004 | 0̲.̲0̲0̲2̲8̲6̲6̲ | 0.0001 |
| synthetic | 100% | 40% | **0.0829** | N/A | **0.005782** | N/A |
| synthetic | 100% | 70% | 0̲.̲0̲5̲0̲8̲ | N/A | **0.002853** | N/A |

### E7. Calibration across graph completion methods (synthetic graphs)

[Full-precision results (CSV)](results/rebuttal/followup/synthetic/e7_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/followup/synthetic/e7_paired.csv)

**Table A11. E7. Calibration across graph completion methods (synthetic graphs).**

| Dataset | Observation | Method | Mean E<sub>c</sub> | SD of E<sub>c</sub> | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x</sub> | SD of E<sub>x</sub> | Mean missing-edge MAE | Missing-edge MAE SD |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic | 40% | ASGC | **3.7359** | 0.9257 | **0.0829** | 0.0268 | 0.0057817 | 0.0058 | 0̲.̲1̲5̲6̲3̲ | 0.0203 |
| synthetic | 40% | GlobalMean | 4.5910 | 1.0432 | 0.0960 | 0.0268 | 0.0066138 | 0.0044 | **0.1553** | 0.0175 |
| synthetic | 40% | GlobalMean+ASGC | 4.0764 | 1.1669 | 0.0861 | 0.0266 | 0.0061097 | 0.0057 | **0.1553** | 0.0175 |
| synthetic | 40% | LowRank | 13.2186 | 1.5943 | 0.1992 | 0.0405 | 0.0101057 | 0.0043 | 0.2991 | 0.0280 |
| synthetic | 40% | LowRank+ASGC | 3̲.̲7̲8̲9̲6̲ | 0.8283 | 0̲.̲0̲8̲3̲8̲ | 0.0250 | 0̲.̲0̲0̲5̲5̲8̲6̲5̲ | 0.0051 | 0.2991 | 0.0280 |
| synthetic | 40% | NodeMean | 5.1973 | 1.1129 | 0.1154 | 0.0297 | 0.0075197 | 0.0067 | 0.1572 | 0.0220 |
| synthetic | 40% | NodeMean+ASGC | 3.9158 | 0.6226 | 0.0860 | 0.0244 | **0.0049023** | 0.0049 | 0.1572 | 0.0220 |
| synthetic | 40% | Raw-GAT | 4.6791 | 1.1499 | 0.0998 | 0.0290 | 0.0069403 | 0.0059 | 0̲.̲1̲5̲6̲3̲ | 0.0203 |
| synthetic | 70% | ASGC | **2.4536** | 0.7668 | 0̲.̲0̲5̲0̲8̲ | 0.0143 | **0.0028530** | 0.0018 | 0.1498 | 0.0198 |
| synthetic | 70% | GlobalMean | 2.7171 | 0.7771 | 0.0571 | 0.0143 | 0.0031459 | 0.0017 | 0̲.̲1̲4̲4̲1̲ | 0.0156 |
| synthetic | 70% | GlobalMean+ASGC | 2.5583 | 0.9303 | 0.0540 | 0.0172 | 0.0032011 | 0.0024 | 0̲.̲1̲4̲4̲1̲ | 0.0156 |
| synthetic | 70% | LowRank | 5.9426 | 1.4501 | 0.1114 | 0.0296 | 0.0074589 | 0.0051 | 0.2694 | 0.0391 |
| synthetic | 70% | LowRank+ASGC | 2.4819 | 0.8479 | 0.0514 | 0.0140 | 0̲.̲0̲0̲2̲9̲0̲8̲5̲ | 0.0019 | 0.2694 | 0.0391 |
| synthetic | 70% | NodeMean | 2.6194 | 0.7027 | 0.0568 | 0.0169 | 0.0035633 | 0.0024 | **0.1415** | 0.0183 |
| synthetic | 70% | NodeMean+ASGC | 2̲.̲4̲7̲5̲2̲ | 0.7908 | **0.0505** | 0.0148 | 0.0030152 | 0.0020 | **0.1415** | 0.0183 |
| synthetic | 70% | Raw-GAT | 2.8062 | 0.9198 | 0.0557 | 0.0170 | 0.0031464 | 0.0017 | 0.1498 | 0.0198 |

### E9. Regularization sensitivity on development graphs (synthetic graphs)

[Full-precision results (CSV)](results/rebuttal/followup/synthetic/e9_summary.csv)

**Table A12. E9. Regularization sensitivity on development graphs (synthetic graphs).**

| Dataset | Ridge penalty λ | Mean E<sub>c</sub> | SD of E<sub>c</sub> | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x</sub> | SD of E<sub>x</sub> | Mean missing-edge MAE | Missing-edge MAE SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic | 0.01 | 3̲.̲3̲9̲3̲1̲ | 1.2689 | 0.06822 | 0.0277 | 0.00462 | 0.0036 | 0.1627 | 0.0200 |
| synthetic | 0.1 | **3.3920** | 1.2713 | 0̲.̲0̲6̲8̲1̲9̲ | 0.0277 | 0̲.̲0̲0̲4̲6̲1̲ | 0.0036 | 0.1627 | 0.0200 |
| synthetic | 1 | 3.4020 | 1.2822 | **0.06815** | 0.0274 | **0.00458** | 0.0036 | 0.1627 | 0.0200 |
| synthetic | 10 | 3.5621 | 1.3056 | 0.06963 | 0.0266 | 0.00476 | 0.0038 | 0.1627 | 0.0200 |
| synthetic | 100 | 3.8465 | 1.5324 | 0.07502 | 0.0283 | 0.00509 | 0.0042 | 0.1627 | 0.0200 |
| synthetic | 1000 | 4.1274 | 1.7093 | 0.07977 | 0.0316 | 0.00535 | 0.0042 | 0.1627 | 0.0200 |
| synthetic | 10000 | 4.1898 | 1.7501 | 0.08101 | 0.0325 | 0.00543 | 0.0042 | 0.1627 | 0.0200 |

### E1. Direct prediction (METR-LA)

[Full-precision results (CSV)](results/rebuttal/metr/e1_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/metr/e1_paired.csv) · [Scenario-level SD](results/rebuttal/metr/e1_sd.csv)

**Table A13. E1. Direct prediction (METR-LA).**

| Dataset | Observation | Method | E<sub>c</sub> | E<sub>w</sub> | E<sub>x,2</sub><sup>METR</sup> | Missing-edge MAE |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| METR-LA | 40% | ASGC | 14.8522 | 0.3820 | 2.9045 | **0.1004** |
| METR-LA | 40% | Direct-Same-Features | 1̲4̲.̲7̲1̲1̲1̲ | 0̲.̲3̲7̲9̲5̲ | 2̲.̲8̲0̲6̲5̲ | N/A |
| METR-LA | 40% | Direct-Strength | 22.3299 | 0.5514 | 5.0664 | N/A |
| METR-LA | 40% | Direct-Weight | N/A | 0.6064 | 5.8471 | N/A |
| METR-LA | 40% | GlobalMean | **14.1276** | **0.3730** | **2.6414** | 0.1490 |
| METR-LA | 40% | NodeMean | 19.5085 | 0.5363 | 3.4809 | 0̲.̲1̲4̲7̲5̲ |
| METR-LA | 40% | Raw-GAT | 20.0816 | 0.5321 | 4.8785 | **0.1004** |
| METR-LA | 70% | ASGC | 9.8633 | 0.2573 | 1.9830 | **0.1002** |
| METR-LA | 70% | Direct-Same-Features | 9̲.̲5̲5̲0̲6̲ | 0̲.̲2̲5̲2̲6̲ | 1̲.̲9̲0̲7̲7̲ | N/A |
| METR-LA | 70% | Direct-Strength | 11.1482 | 0.3035 | 2.6490 | N/A |
| METR-LA | 70% | Direct-Weight | N/A | 0.5354 | 5.9401 | N/A |
| METR-LA | 70% | GlobalMean | **8.9554** | **0.2494** | **1.8341** | 0.1497 |
| METR-LA | 70% | NodeMean | 10.3265 | 0.2926 | 2.2927 | 0̲.̲1̲4̲4̲1̲ |
| METR-LA | 70% | Raw-GAT | 10.7174 | 0.3027 | 2.8176 | **0.1002** |

### E2. Low-rank graph completion (METR-LA)

[Full-precision results (CSV)](results/rebuttal/metr/e2_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/metr/e2_paired.csv) · [Scenario-level SD](results/rebuttal/metr/e2_sd.csv)

**Table A14. E2. Low-rank graph completion (METR-LA).**

| Dataset | Observation | Method | E<sub>c</sub> | E<sub>w</sub> | E<sub>x,2</sub><sup>METR</sup> | Missing-edge MAE |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| METR-LA | 40% | LowRank | 1̲8̲.̲5̲0̲3̲8̲ | 0̲.̲5̲6̲4̲0̲ | 3̲.̲7̲3̲0̲6̲ | 0.1331 |
| METR-LA | 40% | LowRank+ASGC | **14.9475** | **0.3977** | **2.6157** | 0.1331 |
| METR-LA | 70% | LowRank | 1̲1̲.̲3̲9̲7̲6̲ | 0̲.̲3̲1̲9̲5̲ | 2̲.̲7̲7̲4̲8̲ | 0.1329 |
| METR-LA | 70% | LowRank+ASGC | **9.6900** | **0.2552** | **1.9555** | 0.1329 |

### E5. Prediction accuracy (METR-LA)

[Full-precision results (CSV)](results/rebuttal/followup/METR-LA/e5_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/followup/METR-LA/e5_paired.csv)

**Table A15. E5. Prediction accuracy (METR-LA).**

| Dataset | Observation | Method | Mean E<sub>c</sub> | SD of E<sub>c</sub> | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x,2</sub><sup>METR</sup> | SD of E<sub>x,2</sub><sup>METR</sup> | Mean missing-edge MAE | Missing-edge MAE SD |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| METR-LA | 40% | ASGC | **14.8522** | 2.0820 | **0.3820** | 0.0352 | **2.9045** | 0.9590 | 0.1004 | 0.0298 |
| METR-LA | 40% | Direct-Strength | 21.4517 | 4.9339 | 0.5675 | 0.0532 | 6.5055 | 2.1295 | N/A | N/A |
| METR-LA | 40% | Direct-Weight | N/A | N/A | 0.6010 | 0.1136 | 6.2079 | 3.4556 | N/A | N/A |
| METR-LA | 40% | Raw-GAT | 20.0816 | 5.4232 | 0.5321 | 0.0652 | 4.8785 | 2.6919 | 0.1004 | 0.0298 |
| METR-LA | 40% | Visible-Ridge | 1̲4̲.̲9̲6̲2̲0̲ | 2.5792 | 0̲.̲3̲9̲8̲9̲ | 0.0608 | 3̲.̲1̲3̲0̲0̲ | 0.9766 | N/A | N/A |
| METR-LA | 70% | ASGC | **9.8633** | 1.1474 | **0.2573** | 0.0473 | **1.9830** | 0.4685 | 0.1002 | 0.0251 |
| METR-LA | 70% | Direct-Strength | 10.7859 | 2.5327 | 0.2972 | 0.0453 | 2.8690 | 1.0166 | N/A | N/A |
| METR-LA | 70% | Direct-Weight | N/A | N/A | 0.5299 | 0.1321 | 5.7797 | 3.3474 | N/A | N/A |
| METR-LA | 70% | Raw-GAT | 10.7174 | 2.5456 | 0.3027 | 0.0646 | 2.8176 | 0.5884 | 0.1002 | 0.0251 |
| METR-LA | 70% | Visible-Ridge | 1̲0̲.̲5̲6̲8̲0̲ | 1.3125 | 0̲.̲2̲8̲2̲4̲ | 0.0304 | 2̲.̲5̲3̲0̲3̲ | 0.7783 | N/A | N/A |

### E5. Training configurations and computational time (METR-LA)

[Full-precision results (CSV)](results/rebuttal/followup/METR-LA/e5_budget.csv)

**Table A16. E5. Training configurations and computational time (METR-LA).**

| Dataset | Method | Random seed | Configuration | Trainable parameters | Training time (s) | Training loss | Hidden width | Training epochs | Learning rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| METR-LA | Direct-Strength | 2.0261202e+09 | 1 | 3331 | 2.5662 | 0.5956 | 30 | 150 | 0.005 |
| METR-LA | Direct-Strength | 2.0261202e+09 | 1 | 3331 | 3.4950 | 0.7854 | 30 | 150 | 0.005 |
| METR-LA | Direct-Strength | 2.0261202e+09 | 1 | 3331 | 3.2056 | 0.5327 | 30 | 150 | 0.005 |
| METR-LA | Direct-Weight | 2.0261202e+09 | 0 | 2233 | 0.8975 | 0.0121 | 24 | 80 | 0.005 |
| METR-LA | Direct-Weight | 2.0261202e+09 | 0 | 2233 | 0.7755 | 0.0121 | 24 | 80 | 0.005 |
| METR-LA | Direct-Weight | 2.0261202e+09 | 0 | 2233 | 0.7963 | 0.0121 | 24 | 80 | 0.005 |
| METR-LA | Visible-Ridge | N/A | N/A | 17 | N/A | N/A | N/A | N/A | N/A |

### E5. Variation across initializations (METR-LA)

[Full-precision results (CSV)](results/rebuttal/followup/METR-LA/e5_seed_sd.csv)

**Table A17. E5. Variation across initializations (METR-LA).**

| Dataset | Observation | Method | Across-seed SD of E<sub>c</sub> | Across-seed SD of E<sub>w</sub> | Across-seed SD of E<sub>x,2</sub><sup>METR</sup> |
| --- | ---: | --- | ---: | ---: | ---: |
| METR-LA | 40% | Direct-Strength | 3.3518 | 0.0798 | 0.8964 |
| METR-LA | 40% | Direct-Weight | N/A | 0.0176 | 0.4437 |
| METR-LA | 40% | Visible-Ridge | N/A | N/A | N/A |
| METR-LA | 70% | Direct-Strength | 0.5471 | 0.0078 | 0.2194 |
| METR-LA | 70% | Direct-Weight | N/A | 0.0075 | 0.3726 |
| METR-LA | 70% | Visible-Ridge | N/A | N/A | N/A |

### E6. Reference-data sensitivity (METR-LA)

[Full-precision results (CSV)](results/rebuttal/followup/METR-LA/e6_summary.csv)

**Table A18. E6. Reference-data sensitivity (METR-LA).**

| Dataset | Development fraction | Observation | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x,2</sub><sup>METR</sup> | SD of E<sub>x,2</sub><sup>METR</sup> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| METR-LA | 25% | 40% | 0.3890 | 0.0145 | 3.0365 | 0.2175 |
| METR-LA | 25% | 70% | 0.2600 | 0.0067 | 2.0289 | 0.1773 |
| METR-LA | 50% | 40% | **0.3813** | 0.0063 | **2.8853** | 0.1300 |
| METR-LA | 50% | 70% | **0.2551** | 0.0043 | **1.9542** | 0.0721 |
| METR-LA | 75% | 40% | 0̲.̲3̲8̲1̲4̲ | 0.0052 | 2̲.̲8̲9̲7̲8̲ | 0.1293 |
| METR-LA | 75% | 70% | 0̲.̲2̲5̲6̲2̲ | 0.0033 | 1̲.̲9̲7̲0̲5̲ | 0.0510 |
| METR-LA | 100% | 40% | 0.3820 | N/A | 2.9045 | N/A |
| METR-LA | 100% | 70% | 0.2573 | N/A | 1.9830 | N/A |

### E7. Calibration across graph completion methods (METR-LA)

[Full-precision results (CSV)](results/rebuttal/followup/METR-LA/e7_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/followup/METR-LA/e7_paired.csv)

**Table A19. E7. Calibration across graph completion methods (METR-LA).**

| Dataset | Observation | Method | Mean E<sub>c</sub> | SD of E<sub>c</sub> | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x,2</sub><sup>METR</sup> | SD of E<sub>x,2</sub><sup>METR</sup> | Mean missing-edge MAE | Missing-edge MAE SD |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| METR-LA | 40% | ASGC | 1̲4̲.̲8̲5̲2̲2̲ | 2.0820 | 0.38201 | 0.0352 | 2.9045 | 0.9590 | **0.1004** | 0.0298 |
| METR-LA | 40% | GlobalMean | **14.1276** | 1.9327 | **0.37301** | 0.0514 | 2.6414 | 0.5614 | 0.1490 | 0.0254 |
| METR-LA | 40% | GlobalMean+ASGC | 14.9932 | 2.1714 | 0̲.̲3̲7̲3̲0̲2̲ | 0.0449 | 2̲.̲5̲6̲4̲2̲ | 0.5167 | 0.1490 | 0.0254 |
| METR-LA | 40% | LowRank | 18.5038 | 2.3471 | 0.56401 | 0.1031 | 3.7306 | 0.7089 | 0̲.̲1̲3̲3̲1̲ | 0.0245 |
| METR-LA | 40% | LowRank+ASGC | 14.9475 | 1.8048 | 0.39770 | 0.0629 | 2.6157 | 0.3879 | 0̲.̲1̲3̲3̲1̲ | 0.0245 |
| METR-LA | 40% | NodeMean | 19.5085 | 1.5388 | 0.53631 | 0.0857 | 3.4809 | 0.8092 | 0.1475 | 0.0201 |
| METR-LA | 40% | NodeMean+ASGC | 15.1229 | 1.0602 | 0.39390 | 0.0423 | **2.5204** | 0.4822 | 0.1475 | 0.0201 |
| METR-LA | 40% | Raw-GAT | 20.0816 | 5.4232 | 0.53211 | 0.0652 | 4.8785 | 2.6919 | **0.1004** | 0.0298 |
| METR-LA | 70% | ASGC | 9.8633 | 1.1474 | 0.25733 | 0.0473 | 1.9830 | 0.4685 | **0.1002** | 0.0251 |
| METR-LA | 70% | GlobalMean | **8.9554** | 1.0790 | **0.24944** | 0.0359 | 1̲.̲8̲3̲4̲1̲ | 0.3042 | 0.1497 | 0.0291 |
| METR-LA | 70% | GlobalMean+ASGC | 9.7478 | 1.0578 | 0.25175 | 0.0410 | 1.8677 | 0.3882 | 0.1497 | 0.0291 |
| METR-LA | 70% | LowRank | 11.3976 | 1.3894 | 0.31946 | 0.0740 | 2.7748 | 0.9623 | 0̲.̲1̲3̲2̲9̲ | 0.0175 |
| METR-LA | 70% | LowRank+ASGC | 9.6900 | 0.8029 | 0.25520 | 0.0385 | 1.9555 | 0.3978 | 0̲.̲1̲3̲2̲9̲ | 0.0175 |
| METR-LA | 70% | NodeMean | 10.3265 | 1.0505 | 0.29260 | 0.0481 | 2.2927 | 0.5358 | 0.1441 | 0.0262 |
| METR-LA | 70% | NodeMean+ASGC | 9̲.̲4̲5̲6̲9̲ | 0.7651 | 0̲.̲2̲5̲1̲0̲9̲ | 0.0371 | **1.8313** | 0.3346 | 0.1441 | 0.0262 |
| METR-LA | 70% | Raw-GAT | 10.7174 | 2.5456 | 0.30273 | 0.0646 | 2.8176 | 0.5884 | **0.1002** | 0.0251 |

### E9. Regularization sensitivity on development graphs (METR-LA)

[Full-precision results (CSV)](results/rebuttal/followup/METR-LA/e9_summary.csv)

**Table A20. E9. Regularization sensitivity on development graphs (METR-LA).**

| Dataset | Ridge penalty λ | Mean E<sub>c</sub> | SD of E<sub>c</sub> | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x,2</sub><sup>METR</sup> | SD of E<sub>x,2</sub><sup>METR</sup> | Mean missing-edge MAE | Missing-edge MAE SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| METR-LA | 0.01 | 12.5604 | 3.2399 | 0.3600 | 0.0277 | 2.5358 | 1.2203 | 0.0948 | 0.0331 |
| METR-LA | 0.1 | 12.5556 | 3.2337 | 0.3599 | 0.0279 | 2.5343 | 1.2198 | 0.0948 | 0.0331 |
| METR-LA | 1 | 12.5121 | 3.1790 | 0.3586 | 0.0298 | 2.5217 | 1.2157 | 0.0948 | 0.0331 |
| METR-LA | 10 | 1̲2̲.̲3̲0̲2̲6̲ | 2.9605 | 0̲.̲3̲5̲2̲4̲ | 0.0381 | **2.4747** | 1.2086 | 0.0948 | 0.0331 |
| METR-LA | 100 | **12.2535** | 2.8479 | **0.3506** | 0.0473 | 2̲.̲4̲9̲1̲7̲ | 1.3214 | 0.0948 | 0.0331 |
| METR-LA | 1000 | 13.0363 | 2.9620 | 0.3709 | 0.0657 | 2.7854 | 1.6879 | 0.0948 | 0.0331 |
| METR-LA | 10000 | 13.5891 | 3.0455 | 0.3857 | 0.0742 | 3.0070 | 1.8368 | 0.0948 | 0.0331 |

### E8. Transfer across missingness patterns

[Full-precision results (CSV)](results/rebuttal/followup/e8_summary.csv) · [Paired contrasts, confidence intervals and p-values](results/rebuttal/followup/e8_paired.csv)

**Table A21. E8. Transfer across missingness patterns.**

| Missingness pattern | Observation | Training protocol | Method | Mean E<sub>c</sub> | SD of E<sub>c</sub> | Mean E<sub>w</sub> | SD of E<sub>w</sub> | Mean E<sub>x</sub> | SD of E<sub>x</sub> | Mean missing-edge MAE | Missing-edge MAE SD |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block | 40% | matched-mechanism | Direct-Strength | 5̲.̲7̲3̲9̲4̲ | 1.1841 | 0̲.̲1̲2̲1̲6̲ | 0.0346 | 0.00688 | 0.0035 | N/A | N/A |
| Block | 40% | matched-mechanism | Direct-Weight | N/A | N/A | 0.1341 | 0.0329 | 0.01003 | 0.0064 | N/A | N/A |
| Block | 40% | paper-frozen | ASGC | 5.7997 | 1.9304 | 0.1337 | 0.0500 | 0̲.̲0̲0̲6̲3̲1̲ | 0.0047 | 0.1588 | 0.0230 |
| Block | 40% | paper-frozen | Raw-GAT | **5.3920** | 1.4428 | **0.1153** | 0.0427 | **0.00616** | 0.0045 | 0.1588 | 0.0230 |
| Block | 40% | uniform-transfer | Direct-Strength | 5.9371 | 1.5205 | 0.1217 | 0.0378 | 0.00750 | 0.0053 | N/A | N/A |
| Block | 40% | uniform-transfer | Direct-Weight | N/A | N/A | 0.1711 | 0.0683 | 0.01241 | 0.0102 | N/A | N/A |
| Block | 55% | matched-mechanism | Direct-Strength | 4.3890 | 1.0078 | 0.0960 | 0.0258 | 0.00581 | 0.0032 | N/A | N/A |
| Block | 55% | matched-mechanism | Direct-Weight | N/A | N/A | 0.1042 | 0.0277 | 0.00755 | 0.0054 | N/A | N/A |
| Block | 55% | paper-frozen | ASGC | **3.5801** | 1.2288 | **0.0813** | 0.0313 | 0̲.̲0̲0̲5̲7̲3̲ | 0.0051 | 0.1546 | 0.0251 |
| Block | 55% | paper-frozen | Raw-GAT | 4̲.̲0̲1̲9̲7̲ | 1.1886 | 0̲.̲0̲9̲0̲5̲ | 0.0328 | **0.00511** | 0.0042 | 0.1546 | 0.0251 |
| Block | 55% | uniform-transfer | Direct-Strength | 4.3872 | 1.1235 | 0.0947 | 0.0282 | 0.00626 | 0.0041 | N/A | N/A |
| Block | 55% | uniform-transfer | Direct-Weight | N/A | N/A | 0.1259 | 0.0489 | 0.01036 | 0.0081 | N/A | N/A |
| Block | 70% | matched-mechanism | Direct-Strength | 3.0008 | 0.8366 | 0.0648 | 0.0199 | 0.00441 | 0.0029 | N/A | N/A |
| Block | 70% | matched-mechanism | Direct-Weight | N/A | N/A | 0.0783 | 0.0232 | 0.00583 | 0.0048 | N/A | N/A |
| Block | 70% | paper-frozen | ASGC | **2.2614** | 0.7282 | **0.0487** | 0.0182 | **0.00335** | 0.0023 | 0.1548 | 0.0271 |
| Block | 70% | paper-frozen | Raw-GAT | 2̲.̲7̲9̲5̲8̲ | 0.8200 | 0̲.̲0̲6̲2̲0̲ | 0.0202 | 0̲.̲0̲0̲4̲3̲5̲ | 0.0031 | 0.1548 | 0.0271 |
| Block | 70% | uniform-transfer | Direct-Strength | 2.8538 | 0.7483 | 0.0621 | 0.0171 | 0.00462 | 0.0036 | N/A | N/A |
| Block | 70% | uniform-transfer | Direct-Weight | N/A | N/A | 0.0885 | 0.0273 | 0.00807 | 0.0081 | N/A | N/A |
| Target-biased | 40% | matched-mechanism | Direct-Strength | 5.5119 | 1.5146 | 0̲.̲1̲0̲9̲9̲ | 0.0305 | 0.00737 | 0.0068 | N/A | N/A |
| Target-biased | 40% | matched-mechanism | Direct-Weight | N/A | N/A | 0.1265 | 0.0373 | 0.01192 | 0.0122 | N/A | N/A |
| Target-biased | 40% | paper-frozen | ASGC | **4.6875** | 1.1346 | **0.0997** | 0.0299 | 0̲.̲0̲0̲6̲0̲4̲ | 0.0066 | 0.1564 | 0.0241 |
| Target-biased | 40% | paper-frozen | Raw-GAT | 5.5930 | 1.5384 | 0.1169 | 0.0296 | **0.00580** | 0.0041 | 0.1564 | 0.0241 |
| Target-biased | 40% | uniform-transfer | Direct-Strength | 5̲.̲4̲4̲3̲5̲ | 1.0047 | 0.1129 | 0.0282 | 0.00776 | 0.0055 | N/A | N/A |
| Target-biased | 40% | uniform-transfer | Direct-Weight | N/A | N/A | 0.1386 | 0.0398 | 0.01106 | 0.0104 | N/A | N/A |
| Target-biased | 55% | matched-mechanism | Direct-Strength | 4.2592 | 0.9448 | 0̲.̲0̲8̲7̲7̲ | 0.0197 | 0.00586 | 0.0052 | N/A | N/A |
| Target-biased | 55% | matched-mechanism | Direct-Weight | N/A | N/A | 0.0992 | 0.0388 | 0.01080 | 0.0119 | N/A | N/A |
| Target-biased | 55% | paper-frozen | ASGC | **3.5956** | 0.6726 | **0.0753** | 0.0194 | **0.00483** | 0.0033 | 0.1535 | 0.0232 |
| Target-biased | 55% | paper-frozen | Raw-GAT | 4.3305 | 1.0861 | 0.0885 | 0.0277 | 0̲.̲0̲0̲5̲1̲8̲ | 0.0038 | 0.1535 | 0.0232 |
| Target-biased | 55% | uniform-transfer | Direct-Strength | 4̲.̲1̲2̲8̲6̲ | 0.8185 | 0.0880 | 0.0212 | 0.00618 | 0.0044 | N/A | N/A |
| Target-biased | 55% | uniform-transfer | Direct-Weight | N/A | N/A | 0.1038 | 0.0296 | 0.00945 | 0.0084 | N/A | N/A |
| Target-biased | 70% | matched-mechanism | Direct-Strength | 3.2859 | 0.8456 | 0.0684 | 0.0183 | 0.00470 | 0.0041 | N/A | N/A |
| Target-biased | 70% | matched-mechanism | Direct-Weight | N/A | N/A | 0.0834 | 0.0303 | 0.00959 | 0.0097 | N/A | N/A |
| Target-biased | 70% | paper-frozen | ASGC | **2.6307** | 0.7371 | **0.0555** | 0.0191 | **0.00361** | 0.0028 | 0.1498 | 0.0296 |
| Target-biased | 70% | paper-frozen | Raw-GAT | 2̲.̲9̲1̲7̲1̲ | 1.0025 | 0̲.̲0̲6̲2̲1̲ | 0.0227 | 0̲.̲0̲0̲3̲9̲5̲ | 0.0029 | 0.1498 | 0.0296 |
| Target-biased | 70% | uniform-transfer | Direct-Strength | 3.1582 | 0.8447 | 0.0677 | 0.0196 | 0.00466 | 0.0033 | N/A | N/A |
| Target-biased | 70% | uniform-transfer | Direct-Weight | N/A | N/A | 0.0889 | 0.0264 | 0.00841 | 0.0070 | N/A | N/A |
| Uniform | 40% | matched-mechanism | Direct-Strength | 5.4532 | 1.2401 | 0.1088 | 0.0296 | 0.00618 | 0.0045 | N/A | N/A |
| Uniform | 40% | matched-mechanism | Direct-Weight | N/A | N/A | 0.1395 | 0.0367 | 0.01137 | 0.0078 | N/A | N/A |
| Uniform | 40% | paper-frozen | ASGC | **4.3163** | 1.1486 | **0.0886** | 0.0263 | **0.00540** | 0.0035 | 0.1599 | 0.0192 |
| Uniform | 40% | paper-frozen | Raw-GAT | 5̲.̲1̲1̲4̲1̲ | 1.1434 | 0̲.̲1̲0̲5̲0̲ | 0.0280 | 0̲.̲0̲0̲6̲1̲3̲ | 0.0047 | 0.1599 | 0.0192 |
| Uniform | 40% | uniform-transfer | Direct-Strength | 5.4532 | 1.2401 | 0.1088 | 0.0296 | 0.00618 | 0.0045 | N/A | N/A |
| Uniform | 40% | uniform-transfer | Direct-Weight | N/A | N/A | 0.1395 | 0.0367 | 0.01137 | 0.0078 | N/A | N/A |
| Uniform | 55% | matched-mechanism | Direct-Strength | 4̲.̲2̲4̲7̲9̲ | 1.1210 | 0̲.̲0̲8̲5̲3̲ | 0.0279 | 0̲.̲0̲0̲5̲0̲5̲ | 0.0034 | N/A | N/A |
| Uniform | 55% | matched-mechanism | Direct-Weight | N/A | N/A | 0.1085 | 0.0230 | 0.00895 | 0.0069 | N/A | N/A |
| Uniform | 55% | paper-frozen | ASGC | **3.4442** | 0.9542 | **0.0718** | 0.0224 | **0.00450** | 0.0028 | 0.1626 | 0.0328 |
| Uniform | 55% | paper-frozen | Raw-GAT | 4.3015 | 1.2791 | 0.0902 | 0.0300 | 0.00514 | 0.0039 | 0.1626 | 0.0328 |
| Uniform | 55% | uniform-transfer | Direct-Strength | 4̲.̲2̲4̲7̲9̲ | 1.1210 | 0̲.̲0̲8̲5̲3̲ | 0.0279 | 0̲.̲0̲0̲5̲0̲5̲ | 0.0034 | N/A | N/A |
| Uniform | 55% | uniform-transfer | Direct-Weight | N/A | N/A | 0.1085 | 0.0230 | 0.00895 | 0.0069 | N/A | N/A |
| Uniform | 70% | matched-mechanism | Direct-Strength | 3.1791 | 0.7370 | 0.0657 | 0.0205 | 0.00395 | 0.0028 | N/A | N/A |
| Uniform | 70% | matched-mechanism | Direct-Weight | N/A | N/A | 0.0886 | 0.0196 | 0.00820 | 0.0067 | N/A | N/A |
| Uniform | 70% | paper-frozen | ASGC | **2.5854** | 0.6814 | **0.0560** | 0.0179 | **0.00300** | 0.0018 | 0.1588 | 0.0290 |
| Uniform | 70% | paper-frozen | Raw-GAT | 2̲.̲9̲8̲4̲0̲ | 0.7942 | 0̲.̲0̲6̲4̲2̲ | 0.0204 | 0̲.̲0̲0̲3̲8̲2̲ | 0.0026 | 0.1588 | 0.0290 |
| Uniform | 70% | uniform-transfer | Direct-Strength | 3.1791 | 0.7370 | 0.0657 | 0.0205 | 0.00395 | 0.0028 | N/A | N/A |
| Uniform | 70% | uniform-transfer | Direct-Weight | N/A | N/A | 0.0886 | 0.0196 | 0.00820 | 0.0067 | N/A | N/A |

In Table A21, the lowest and second-lowest distinct mean errors are compared within each combination of missingness mechanism and graph observation ratio.
