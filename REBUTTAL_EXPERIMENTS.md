# ASGC supplementary experiments

## Scope and evaluation protocol

This appendix accompanies the ICASSP 2027 submission *Aggregation-Aware Strength-Guided Calibration for Information Fusion over Incomplete Directed Graphs*. It contains the supplementary experiments. The submission baseline is commit `b240974853719fe3a8b4e03863081898f3ce6ab0`. The author response is maintained separately.

The synthetic comparison uses 20 development graphs and 20 independently generated sealed test graphs, with 10 test graphs at each observation ratio (40% and 70%). Each graph has 10 nodes, 90 directed non-self candidates, and a 6 × 4 signal per node. The METR-LA experiment uses four development and six test groups of 20 sensors, with mutually disjoint sensor sets and 380 directed candidates per group. Each group has two masks per ratio, so there are 16 development scenarios and 24 test scenarios. The 40% observed set is nested in the 70% set within a mask repetition. The node descriptors and imputation statistics use the first 70% of the signal series. Fusion is evaluated on 12-step windows ending in the next 10%. The remaining observations are outside this evaluation.

All methods in a dataset and condition share the test graphs, masks, signal preprocessing, reference quantities and metrics. A graph-specific test GAT uses observed fit edges for supervision and held-out observed edges for early stopping, following the original protocol. Hidden edge labels are excluded from GAT training and prediction. Complete reference labels used for direct prediction and calibration come exclusively from development graphs. In E8, reference strengths also define the simulated target-biased deletion distribution. This is part of the benchmark construction, and the direct models receive only the resulting visible graph and node features.

We report absolute error in incoming strengths ($E_c$), normalized weights ($E_w$), fused signals ($E_x$), and MAE over hidden candidate edges. $E_x$ is the channel-weighted L1 signal error on synthetic graphs and the mean temporal-window L2 error on METR-LA. Direct-Weight has no identified incoming-strength vector. All direct methods have no edge-level prediction for evaluation. Their corresponding entries are N/A. Smaller errors are better.

## E1 and E2. Direct prediction and modular calibration

| Method | Definition |
|---|---|
| GlobalMean | Fill missing edges with the graph-wide observed mean, then sum and normalize. |
| NodeMean | Fill missing edges with the target's observed incoming mean, falling back to the graph-wide mean when no incoming edge is observed. |
| Raw-GAT | Complete edges with the frozen GAT protocol and compute strengths directly from the completed adjacency. |
| ASGC | Extract eight statistics from observed incoming edges and predictions on missing incoming edges. Standardize on development graphs, fit a ridge model to the incoming-strength residual, add the correction, project onto the node-wise feasible interval, and normalize. |
| Direct-Same-Features | Fit absolute incoming strength with the same eight features, development fit, regularization and projection as ASGC. |
| Direct-Strength | Apply a directed weighted message-passing model to signal descriptors, the observed adjacency and visible degree/mass statistics. Its node head predicts the unobserved contribution within the feasible strength interval. |
| Direct-Weight | Use the same family of observed-graph encoders and predict normalized weights through a softmax node head. |
| LowRank | Apply 60 iterations of rank-at-most-three SVD completion with a 0.1 singular-value threshold, reapplying the observed entries and zero diagonal at each iteration and clipping to [0,1]. |
| LowRank+ASGC | Fit ASGC on development LowRank completions and apply it to the corresponding test completions. |

The eight features (Eq. 9) are preliminary incoming strength, observed mass, predicted missing mass, observed count, missing count, observed mean, predicted missing mean and predicted missing population standard deviation. Empty means and deviations are zero. The ridge target in Eq. 10 is reference minus preliminary strength. The projection interval is the observed incoming mass through that mass plus the missing candidate count. The normalization in Eq. 11 uses epsilon 0.01. The frozen ridge regularization is 1 for synthetic data and 100 for METR-LA.

E1 uses one initialization and 150 Adam epochs for each direct GNN, with a learning rate of 0.005 and weight decay of 0.0001. Each such model has 457 parameters on synthetic data and 3,331 on METR-LA. The METR-LA Raw-GAT has 3,475 parameters. A historical synthetic GAT size was not verified from the saved checkpoint artifacts. Each ridge head fits eight coefficients and an intercept; the mean baselines fit no global parameters. Direct GNN and edge GAT supervision and optimization budgets differ. E5 adds a controlled development-only search for the direct GNNs.

ASGC yields lower average fusion error than the tested graph-only direct GNNs in E1. Direct-Same-Features gives close results. On METR-LA, both GlobalMean and Direct-Same-Features attain lower mean fusion errors at both ratios, with paired bootstrap intervals spanning zero. This limits claims about the necessity of residual parameterization. E2 improves all three mean downstream metrics in all four dataset–ratio settings when calibrating the low-rank reconstruction. Edge MAE is unchanged within each reconstruction/calibration pair.

## E3 and E4. Scaling and deterministic bounds

E3 uses independent development and test graphs at each of 10, 20, 40 and 80 nodes, with the original signal and graph generation families and two replicates for each of five profiles. Development and test use the same node count. Each bottom-level graph has masks at both ratios. The common DenseGAT protocol uses a 24-dimensional signal input and caps fitting at 60 epochs. This N=10 experiment uses a separate protocol from Table 1. The full timed path includes test data preparation, GAT fitting/inference, calibration and metric computation. Offline ridge fitting is outside that timing. The calibration benchmark includes feature extraction, regression and projection, with two warm-ups and ten timed repetitions per scenario. The table gives the mean of per-scenario calibration medians. Single-threaded CPU timings describe the recorded experimental environment. A synthetic 10-node, 70% condition shows a small increase in fusion error after calibration.

For N nodes and M candidate edges, feature construction performs O(M) work given the candidate entries and their mask. With fixed feature dimension eight, the ridge prediction, projection and normalization take O(N) work. A streaming reduction over candidates needs O(N) state for per-target moments. The released NumPy implementation materializes dense masks and temporary arrays, so its auxiliary space is O(N²). The logged traced allocation peak excludes already resident arrays and Torch allocations. Candidate-level GAT training and total memory are outside that measurement.

E4 pairs 20 Fig. 3 scenes and re-evaluates Eq. 12. The normalization denominator is the maximum of the true and estimated shifted total strengths and is recomputed for each method. A decrease in $E_c$ alone does not establish that the bound tightens. The weight bound and realized weight error both decrease in 16 scenes. For signals, each decreases in 16 scenes, but only 13 scenes exhibit both changes. Six scenes show disagreement in the decrease indicators. The bound controls the realized error from above and does not imply that an individual calibration improves it.

## E5–E9. Stability, calibration data, reconstruction, missingness and regularization

**E5.** Three predefined initializations (2026120211–2026120213) and three configurations per dataset and GNN objective are evaluated in four graph-grouped development folds. The selection score is mean held-out $E_w$, averaged over graphs and initializations. All three seeds are refitted on the full development set with the selected configuration. Visible-Ridge uses signal descriptors and observed in/out sums and counts, with development-fitted standardization, ridge penalty 1 and the strength projection. It fits 29 parameters on synthetic graphs and 17 on METR-LA. Its average fusion error is above ASGC in the four conditions, with paired intervals crossing zero. There is no seed or parameter selection based on test results. The budget table records final models, and the CSV retains every candidate validation score.

**E6.** Fit calibration on 25%, 50%, 75% and 100% of the development graphs while fixing the test graphs and completed adjacencies. Synthetic subsets contain 5, 10, 15, or 20 graphs. METR-LA subsets contain 1, 2, 3, or 4 groups, equating to 4, 8, 12, or 16 development scenarios. We enumerate all subsets when at most 12 exist and draw 12 distinct subsets at preset seeds otherwise. Reported SD is across subsets at a fixed fraction; 100% has one fit. The METR-LA mean fusion error is slightly lower at 50% than at 100% for both ratios, so the measured relationship is not monotonic.

**E7.** GlobalMean+ASGC and NodeMean+ASGC use separately fitted development calibration models. The E1 GAT and E2 low-rank results are carried forward without refitting. NodeMean calibration reduces the average fusion error in all four conditions. GlobalMean calibration increases it at 70% on both datasets. The experiment supports calibration across several completion mechanisms with performance that remains dependent on the starting reconstruction.

**E8.** Reuse the original 20 robustness graphs at 40%, 55%, and 70% under Uniform, Target-biased, and Block masks. Target-biased deletion uses incoming reference strength plus a small offset as the target weight. Block deletion gives weight four to incoming edges at three randomly selected targets and weight one elsewhere. The 180 original test masks and GAT predictions are fixed. Direct methods use their E5 synthetic configurations and three seeds. In the matched condition, each direct model sees the same mask mechanism on development graphs. In the transfer condition, it sees only Uniform masks on development graphs. Raw-GAT and the original uniform-development ASGC are held fixed across comparisons. Neither direct method has lower mean fusion error than ASGC in any of the nine cells, in either regime. This result applies to the tested models and protocols.

**E9.** Sweep ridge penalties 0.01, 0.1, 1, 10, 100, 1000 and 10000 using graph-grouped development folds. The scaler is fitted inside each fold. The minimum development $E_w$ occurs at the frozen values, 1 and 100 respectively. METR-LA development fusion error reaches its minimum at 10. This sensitivity analysis leaves the test configurations fixed.

## AggregateBasic consistency correction and signal profiles

The historical AggregateBasic implementation uses observed mass, predicted missing mass, observed count and missing count. The archive label lists preliminary strength and the two mass terms. Under identical five-fold validation and the historical whole-graph projection, the four-feature implementation reproduces $E_w=0.071538$ while the labeled three-feature variant gives $0.081738$. With the node-wise projection used for the submitted main method, the two values are $0.071676$ and $0.081778$, respectively. The archived ablation row should be described as the historical four-feature implementation with whole-graph projection. The submitted main method and frozen result files are retained.

The five profiles alter the node signals in preference-logit space. Template columns are centered and normalized by their maximum absolute amplitude. The baseline applies no offset. The moderate and severe two-camp profiles use a shared template with offsets ±1.75 and ±3.0 times the template, with balanced camps. The minority-outlier profile assigns approximately 20% of nodes to the minority, with coefficient −1 versus the minority/majority count ratio for the majority, multiplying by 3.25 and a shared template. The three-camp profile assigns permuted node ranks modulo three and applies 2.25 times a separately generated template to each camp. The transform is inverted before imposing missing signals and applying the original imputation and normalization.

## Statistical treatment and limitations

Paired contrasts are candidate minus reference. Masks and seeds are averaged within each graph before paired inference. Reported 95% intervals are based on 5,000 graph-level bootstrap resamples. The two-sided sign-flip test enumerates all signs for the smaller groups and uses 10,000 Monte Carlo permutations for the 20-graph E8 groups. These are exploratory, unadjusted contrasts. A confidence interval spanning zero is not evidence of equivalence. The graph-level SD and between-seed or between-subset SD are reported separately. E1/E2 descriptive SDs are scenario-level, whereas their inference is graph-level.

The experiments span one synthetic generator family and one real network with six test groups. The METR-LA supplement uses a same-protocol replay with small differences from the deposited frozen values. The published baseline remains the source for those values. Comparisons establish empirical performance under the tested settings. They do not establish a universal advantage over direct prediction or a guarantee of improvement for every graph, missingness process or completion method.

## Reproduction and complete results

See [the experiment index and reproduction commands](docs/REBUTTAL_REPRODUCTION.md) for inputs, code, configurations and restrictions. The following tables reproduce the saved aggregates. The full-precision per-scenario data, descriptive SDs, selected budgets, and complete paired statistics (including intervals and p-values) are linked at each table. Bold indicates the lowest mean fusion error within an E1 or E5 dataset–ratio block, where available. It has no significance interpretation.

## Tables

### AggregateBasic

[Full precision CSV](results/rebuttal/aggregate/aggregate_basic_summary.csv)

| method | projection | E_w | E_x |
|---|---|---|---|
| AggregateFull | historical-graph-wide | 0.068904616 | 0.0044308922 |
| AggregateFull | paper-node-wise | 0.068894705 | 0.0044289125 |
| BiasOnly | historical-graph-wide | 0.08121722 | 0.0054693194 |
| BiasOnly | paper-node-wise | 0.081344633 | 0.0054537531 |
| historical-four | historical-graph-wide | 0.07153765 | 0.0049631621 |
| historical-four | paper-node-wise | 0.071676254 | 0.004973083 |
| paper-three | historical-graph-wide | 0.08173835 | 0.0054904635 |
| paper-three | paper-node-wise | 0.081777848 | 0.0054908282 |

### E3 scale and runtime

[Full precision CSV](results/rebuttal/scale/e3_scale_summary.csv)

| nodes | candidates | ratio | method | E_c | E_w | E_x | edge_mae | gat_seconds | calibration_seconds | full_seconds | feature_traced_peak_bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 90 | 0.4 | ASGC | 4.190552 | 0.092911294 | 0.0069375809 | 0.15263086 | 0.17075699 | 0.00062239 | 0.19299848 | 5653 |
| 10 | 90 | 0.4 | Raw-GAT | 4.7471854 | 0.10459923 | 0.0084589581 | 0.15263086 | 0.17075699 | N/A | N/A | N/A |
| 10 | 90 | 0.7 | ASGC | 2.3807073 | 0.052971193 | 0.0044964349 | 0.15274061 | 0.17348616 | 0.0006418 | 0.1954956 | 5653 |
| 10 | 90 | 0.7 | Raw-GAT | 2.8971832 | 0.060340387 | 0.0043413033 | 0.15274061 | 0.17348616 | N/A | N/A | N/A |
| 20 | 380 | 0.4 | ASGC | 13.493988 | 0.067910625 | 0.0030469885 | 0.15913295 | 0.21057518 | 0.000861305 | 0.23472713 | 11896 |
| 20 | 380 | 0.4 | Raw-GAT | 17.593939 | 0.082260463 | 0.0031922038 | 0.15913295 | 0.21057518 | N/A | N/A | N/A |
| 20 | 380 | 0.7 | ASGC | 7.5584991 | 0.038314785 | 0.0014504834 | 0.15402346 | 0.22752279 | 0.00085222 | 0.25213684 | 11896 |
| 20 | 380 | 0.7 | Raw-GAT | 8.8737791 | 0.045643804 | 0.001725414 | 0.15402346 | 0.22752279 | N/A | N/A | N/A |
| 40 | 1560 | 0.4 | ASGC | 39.112698 | 0.049266042 | 0.0011018138 | 0.15152951 | 0.35648541 | 0.00146196 | 0.38846519 | 42056 |
| 40 | 1560 | 0.4 | Raw-GAT | 67.228684 | 0.086163091 | 0.0015749816 | 0.15152951 | 0.35648541 | N/A | N/A | N/A |
| 40 | 1560 | 0.7 | ASGC | 21.965478 | 0.027846504 | 0.00058083695 | 0.15427278 | 0.38577521 | 0.001518415 | 0.41667826 | 42056 |
| 40 | 1560 | 0.7 | Raw-GAT | 36.753675 | 0.047014557 | 0.00094246255 | 0.15427278 | 0.38577521 | N/A | N/A | N/A |
| 80 | 6320 | 0.4 | ASGC | 115.81198 | 0.035590804 | 0.00088194014 | 0.15880431 | 0.75217667 | 0.00266674 | 0.79945374 | 162608 |
| 80 | 6320 | 0.4 | Raw-GAT | 264.47652 | 0.080928858 | 0.0017396468 | 0.15880431 | 0.75217667 | N/A | N/A | N/A |
| 80 | 6320 | 0.7 | ASGC | 63.99992 | 0.019667833 | 0.00034277885 | 0.15726095 | 0.86404703 | 0.002599895 | 0.91136562 | 162608 |
| 80 | 6320 | 0.7 | Raw-GAT | 134.02562 | 0.041698306 | 0.00078021727 | 0.15726095 | 0.86404703 | N/A | N/A | N/A |

### E4 deterministic bounds

[Full precision CSV](results/rebuttal/bounds/e4_bound_summary.csv)

| bound | error | scenarios | tighter | error_lower | both | bound_only | error_only | neither | mean_bound_delta | mean_error_delta |
|---|---|---|---|---|---|---|---|---|---|---|
| B_w | E_w | 20 | 16 | 16 | 16 | 0 | 0 | 4 | -0.029161714 | -0.010786717 |
| B_x | E_x | 20 | 16 | 16 | 13 | 3 | 3 | 1 | -0.0044858466 | -0.00071885038 |

### E1 / synthetic

[Full precision CSV](results/rebuttal/synthetic/e1_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/synthetic/e1_paired.csv) · [Scenario-level SD](results/rebuttal/synthetic/e1_sd.csv)

| dataset | ratio | method | E_c | E_w | E_x | edge_mae |
|---|---|---|---|---|---|---|
| synthetic | 0.4 | ASGC | 3.7359112 | 0.082869335 | 0.0057817292 | 0.15633242 |
| synthetic | 0.4 | Direct-Same-Features | 3.7384925 | 0.082982557 | **0.0057700257** | N/A |
| synthetic | 0.4 | Direct-Strength | 6.4232936 | 0.11696819 | 0.01011946 | N/A |
| synthetic | 0.4 | Direct-Weight | N/A | 0.12719096 | 0.0093712854 | N/A |
| synthetic | 0.4 | GlobalMean | 4.5910493 | 0.096039382 | 0.0066137598 | 0.15530077 |
| synthetic | 0.4 | NodeMean | 5.1973205 | 0.11537331 | 0.0075197269 | 0.15717206 |
| synthetic | 0.4 | Raw-GAT | 4.6791128 | 0.099758588 | 0.0069403322 | 0.15633242 |
| synthetic | 0.7 | ASGC | 2.4535746 | 0.050767225 | 0.0028529812 | 0.14984184 |
| synthetic | 0.7 | Direct-Same-Features | 2.4564517 | 0.050668244 | **0.0028275381** | N/A |
| synthetic | 0.7 | Direct-Strength | 3.9290478 | 0.069529297 | 0.0059137299 | N/A |
| synthetic | 0.7 | Direct-Weight | N/A | 0.071762233 | 0.0055428176 | N/A |
| synthetic | 0.7 | GlobalMean | 2.7170888 | 0.057126646 | 0.0031459182 | 0.14406016 |
| synthetic | 0.7 | NodeMean | 2.6194458 | 0.056827517 | 0.0035632836 | 0.14148769 |
| synthetic | 0.7 | Raw-GAT | 2.8061563 | 0.055687415 | 0.0031464446 | 0.14984184 |

### E2 / synthetic

[Full precision CSV](results/rebuttal/synthetic/e2_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/synthetic/e2_paired.csv) · [Scenario-level SD](results/rebuttal/synthetic/e2_sd.csv)

| dataset | ratio | method | E_c | E_w | E_x | edge_mae |
|---|---|---|---|---|---|---|
| synthetic | 0.4 | LowRank | 13.218629 | 0.19920729 | 0.010105699 | 0.29905196 |
| synthetic | 0.4 | LowRank+ASGC | 3.7896253 | 0.083750253 | 0.005586451 | 0.29905196 |
| synthetic | 0.7 | LowRank | 5.9425774 | 0.11143389 | 0.00745886 | 0.26939252 |
| synthetic | 0.7 | LowRank+ASGC | 2.48195 | 0.051403735 | 0.0029084792 | 0.26939252 |

### E5 accuracy / synthetic

[Full precision CSV](results/rebuttal/followup/synthetic/e5_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/followup/synthetic/e5_paired.csv)

| dataset | ratio | method | E_c_mean | E_c_std | E_w_mean | E_w_std | E_x_mean | E_x_std | edge_mae_mean | edge_mae_std |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | 0.4 | ASGC | 3.7359112 | 0.92567095 | 0.082869335 | 0.02677947 | **0.0057817292** | 0.005778453 | 0.15633242 | 0.020256543 |
| synthetic | 0.4 | Direct-Strength | 5.0689436 | 1.4326413 | 0.097263832 | 0.029821183 | 0.0086607624 | 0.0070158893 | N/A | N/A |
| synthetic | 0.4 | Direct-Weight | N/A | N/A | 0.14015682 | 0.043645322 | 0.013063165 | 0.013107234 | N/A | N/A |
| synthetic | 0.4 | Raw-GAT | 4.6791128 | 1.1498693 | 0.099758588 | 0.029042456 | 0.0069403322 | 0.0059220801 | 0.15633242 | 0.020256543 |
| synthetic | 0.4 | Visible-Ridge | 4.3069247 | 1.081399 | 0.089182494 | 0.031173667 | 0.007767863 | 0.0069016828 | N/A | N/A |
| synthetic | 0.7 | ASGC | 2.4535746 | 0.76677772 | 0.050767225 | 0.014310902 | **0.0028529812** | 0.0017862687 | 0.14984184 | 0.019813718 |
| synthetic | 0.7 | Direct-Strength | 3.1200981 | 0.72847679 | 0.059484884 | 0.012604579 | 0.003832438 | 0.0026629611 | N/A | N/A |
| synthetic | 0.7 | Direct-Weight | N/A | N/A | 0.077955838 | 0.021031624 | 0.0059565951 | 0.0042129242 | N/A | N/A |
| synthetic | 0.7 | Raw-GAT | 2.8061563 | 0.9198041 | 0.055687415 | 0.01700811 | 0.0031464446 | 0.0017395766 | 0.14984184 | 0.019813718 |
| synthetic | 0.7 | Visible-Ridge | 3.1765333 | 0.79301364 | 0.063774444 | 0.011703572 | 0.0046133078 | 0.0047120617 | N/A | N/A |

### E5 budgets / synthetic

[Full precision CSV](results/rebuttal/followup/synthetic/e5_budget.csv)

| dataset | method | seed | candidate | parameters | seconds | train_loss | direct_hidden | direct_epochs | direct_lr |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | Direct-Strength | 2.0261202e+09 | 0 | 457 | 1.531071 | 0.28055614 | 8 | 80 | 0.005 |
| synthetic | Direct-Strength | 2.0261202e+09 | 0 | 457 | 1.2932254 | 0.28252926 | 8 | 80 | 0.005 |
| synthetic | Direct-Strength | 2.0261202e+09 | 0 | 457 | 1.1849899 | 0.27911896 | 8 | 80 | 0.005 |
| synthetic | Direct-Weight | 2.0261202e+09 | 1 | 457 | 8.6487583 | 0.0033268544 | 8 | 150 | 0.005 |
| synthetic | Direct-Weight | 2.0261202e+09 | 1 | 457 | 10.24408 | 0.0036239196 | 8 | 150 | 0.005 |
| synthetic | Direct-Weight | 2.0261202e+09 | 1 | 457 | 7.1751438 | 0.0034513711 | 8 | 150 | 0.005 |
| synthetic | Visible-Ridge | N/A | N/A | 29 | N/A | N/A | N/A | N/A | N/A |

### E5 across-seed SD / synthetic

[Full precision CSV](results/rebuttal/followup/synthetic/e5_seed_sd.csv)

| dataset | ratio | method | E_c | E_w | E_x |
|---|---|---|---|---|---|
| synthetic | 0.4 | Direct-Strength | 0.10962038 | 0.0015097089 | 0.00054000679 |
| synthetic | 0.4 | Direct-Weight | N/A | 0.0062383122 | 0.0033778703 |
| synthetic | 0.4 | Visible-Ridge | N/A | N/A | N/A |
| synthetic | 0.7 | Direct-Strength | 0.12716571 | 0.0017667167 | 0.00029807595 |
| synthetic | 0.7 | Direct-Weight | N/A | 0.0012551437 | 0.00041533317 |
| synthetic | 0.7 | Visible-Ridge | N/A | N/A | N/A |

### E6 data sensitivity / synthetic

[Full precision CSV](results/rebuttal/followup/synthetic/e6_summary.csv)

| dataset | fraction | ratio | E_w_mean | E_w_std | E_x_mean | E_x_std |
|---|---|---|---|---|---|---|
| synthetic | 0.25 | 0.4 | 0.087233332 | 0.0025884512 | 0.0062784213 | 0.00037784855 |
| synthetic | 0.25 | 0.7 | 0.055123722 | 0.0039132743 | 0.00335448 | 0.00046778864 |
| synthetic | 0.5 | 0.4 | 0.084302849 | 0.0019249259 | 0.0058490004 | 0.00014818277 |
| synthetic | 0.5 | 0.7 | 0.052004805 | 0.0012751093 | 0.0029056619 | 0.00020730284 |
| synthetic | 0.75 | 0.4 | 0.08352562 | 0.0011716823 | 0.0058471292 | 9.4829496e-05 |
| synthetic | 0.75 | 0.7 | 0.050714905 | 0.00038833686 | 0.0028661587 | 6.6934749e-05 |
| synthetic | 1 | 0.4 | 0.082869335 | N/A | 0.0057817292 | N/A |
| synthetic | 1 | 0.7 | 0.050767225 | N/A | 0.0028529812 | N/A |

### E7 modularity / synthetic

[Full precision CSV](results/rebuttal/followup/synthetic/e7_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/followup/synthetic/e7_paired.csv)

| dataset | ratio | method | E_c_mean | E_c_std | E_w_mean | E_w_std | E_x_mean | E_x_std | edge_mae_mean | edge_mae_std |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | 0.4 | ASGC | 3.7359112 | 0.92567095 | 0.082869335 | 0.02677947 | 0.0057817292 | 0.005778453 | 0.15633242 | 0.020256543 |
| synthetic | 0.4 | GlobalMean | 4.5910493 | 1.0432177 | 0.096039382 | 0.02681844 | 0.0066137598 | 0.0043810667 | 0.15530077 | 0.017460472 |
| synthetic | 0.4 | GlobalMean+ASGC | 4.0764357 | 1.1668648 | 0.08611057 | 0.02658739 | 0.006109722 | 0.0057337165 | 0.15530077 | 0.017460472 |
| synthetic | 0.4 | LowRank | 13.218629 | 1.594296 | 0.19920729 | 0.040515069 | 0.010105699 | 0.0043016523 | 0.29905196 | 0.027983292 |
| synthetic | 0.4 | LowRank+ASGC | 3.7896253 | 0.82825036 | 0.083750253 | 0.02496704 | 0.005586451 | 0.0050967136 | 0.29905196 | 0.027983292 |
| synthetic | 0.4 | NodeMean | 5.1973205 | 1.1129389 | 0.11537331 | 0.029710427 | 0.0075197269 | 0.0066682036 | 0.15717206 | 0.021988792 |
| synthetic | 0.4 | NodeMean+ASGC | 3.9158287 | 0.62262484 | 0.085977835 | 0.024399228 | 0.0049022579 | 0.0049431251 | 0.15717206 | 0.021988792 |
| synthetic | 0.4 | Raw-GAT | 4.6791128 | 1.1498693 | 0.099758588 | 0.029042456 | 0.0069403322 | 0.0059220801 | 0.15633242 | 0.020256543 |
| synthetic | 0.7 | ASGC | 2.4535746 | 0.76677772 | 0.050767225 | 0.014310902 | 0.0028529812 | 0.0017862687 | 0.14984184 | 0.019813718 |
| synthetic | 0.7 | GlobalMean | 2.7170888 | 0.77713107 | 0.057126646 | 0.014268283 | 0.0031459182 | 0.0016803216 | 0.14406016 | 0.015604754 |
| synthetic | 0.7 | GlobalMean+ASGC | 2.5583385 | 0.93033866 | 0.053958158 | 0.017172902 | 0.0032011444 | 0.0023809586 | 0.14406016 | 0.015604754 |
| synthetic | 0.7 | LowRank | 5.9425774 | 1.4501102 | 0.11143389 | 0.029571337 | 0.00745886 | 0.0051287486 | 0.26939252 | 0.039127122 |
| synthetic | 0.7 | LowRank+ASGC | 2.48195 | 0.84790042 | 0.051403735 | 0.014032632 | 0.0029084792 | 0.0018952711 | 0.26939252 | 0.039127122 |
| synthetic | 0.7 | NodeMean | 2.6194458 | 0.70274747 | 0.056827517 | 0.016907632 | 0.0035632836 | 0.0024219065 | 0.14148769 | 0.018313446 |
| synthetic | 0.7 | NodeMean+ASGC | 2.4752453 | 0.79080843 | 0.05052564 | 0.014839687 | 0.0030151962 | 0.0019525218 | 0.14148769 | 0.018313446 |
| synthetic | 0.7 | Raw-GAT | 2.8061563 | 0.9198041 | 0.055687415 | 0.01700811 | 0.0031464446 | 0.0017395766 | 0.14984184 | 0.019813718 |

### E9 development CV / synthetic

[Full precision CSV](results/rebuttal/followup/synthetic/e9_summary.csv)

| dataset | alpha | E_c_mean | E_c_std | E_w_mean | E_w_std | E_x_mean | E_x_std | edge_mae_mean | edge_mae_std |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | 0.01 | 3.3931241 | 1.2689354 | 0.068221375 | 0.027689157 | 0.0046213583 | 0.0035658597 | 0.16273639 | 0.020048819 |
| synthetic | 0.1 | 3.3919823 | 1.2712561 | 0.068190414 | 0.027667705 | 0.0046131966 | 0.0035661869 | 0.16273639 | 0.020048819 |
| synthetic | 1 | 3.4019674 | 1.2822036 | 0.068151513 | 0.027414968 | 0.0045828284 | 0.0035823617 | 0.16273639 | 0.020048819 |
| synthetic | 10 | 3.5620576 | 1.3056112 | 0.069627786 | 0.026643097 | 0.0047557367 | 0.0038310917 | 0.16273639 | 0.020048819 |
| synthetic | 100 | 3.8465414 | 1.5324169 | 0.075016797 | 0.028279076 | 0.0050875415 | 0.004208321 | 0.16273639 | 0.020048819 |
| synthetic | 1000 | 4.1273514 | 1.7093412 | 0.079767006 | 0.031604958 | 0.0053480835 | 0.0042356421 | 0.16273639 | 0.020048819 |
| synthetic | 10000 | 4.1897717 | 1.7501466 | 0.081010378 | 0.032469957 | 0.0054259214 | 0.0042359537 | 0.16273639 | 0.020048819 |

### E1 / metr

[Full precision CSV](results/rebuttal/metr/e1_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/metr/e1_paired.csv) · [Scenario-level SD](results/rebuttal/metr/e1_sd.csv)

| dataset | ratio | method | E_c | E_w | E_x | edge_mae |
|---|---|---|---|---|---|---|
| METR-LA | 0.4 | ASGC | 14.852174 | 0.38201331 | 2.9045068 | 0.1004291 |
| METR-LA | 0.4 | Direct-Same-Features | 14.71112 | 0.37952252 | 2.8064578 | N/A |
| METR-LA | 0.4 | Direct-Strength | 22.329902 | 0.55136536 | 5.0664474 | N/A |
| METR-LA | 0.4 | Direct-Weight | N/A | 0.60643501 | 5.8470889 | N/A |
| METR-LA | 0.4 | GlobalMean | 14.127613 | 0.37301497 | **2.6413857** | 0.14901368 |
| METR-LA | 0.4 | NodeMean | 19.508451 | 0.53630741 | 3.4808875 | 0.14745167 |
| METR-LA | 0.4 | Raw-GAT | 20.081579 | 0.53210681 | 4.8784861 | 0.1004291 |
| METR-LA | 0.7 | ASGC | 9.8632877 | 0.25732687 | 1.982975 | 0.10017936 |
| METR-LA | 0.7 | Direct-Same-Features | 9.5505835 | 0.25263171 | 1.9076759 | N/A |
| METR-LA | 0.7 | Direct-Strength | 11.148245 | 0.30351501 | 2.6489885 | N/A |
| METR-LA | 0.7 | Direct-Weight | N/A | 0.53538053 | 5.9400935 | N/A |
| METR-LA | 0.7 | GlobalMean | 8.9553898 | 0.24944189 | **1.8340564** | 0.14972026 |
| METR-LA | 0.7 | NodeMean | 10.326528 | 0.29260152 | 2.29268 | 0.14407803 |
| METR-LA | 0.7 | Raw-GAT | 10.717417 | 0.30273467 | 2.8176325 | 0.10017936 |

### E2 / metr

[Full precision CSV](results/rebuttal/metr/e2_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/metr/e2_paired.csv) · [Scenario-level SD](results/rebuttal/metr/e2_sd.csv)

| dataset | ratio | method | E_c | E_w | E_x | edge_mae |
|---|---|---|---|---|---|---|
| METR-LA | 0.4 | LowRank | 18.503788 | 0.56401386 | 3.730616 | 0.13314333 |
| METR-LA | 0.4 | LowRank+ASGC | 14.947528 | 0.39770279 | 2.6157086 | 0.13314333 |
| METR-LA | 0.7 | LowRank | 11.397552 | 0.31945762 | 2.7748101 | 0.13294595 |
| METR-LA | 0.7 | LowRank+ASGC | 9.6899941 | 0.25520415 | 1.9555384 | 0.13294595 |

### E5 accuracy / METR-LA

[Full precision CSV](results/rebuttal/followup/METR-LA/e5_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/followup/METR-LA/e5_paired.csv)

| dataset | ratio | method | E_c_mean | E_c_std | E_w_mean | E_w_std | E_x_mean | E_x_std | edge_mae_mean | edge_mae_std |
|---|---|---|---|---|---|---|---|---|---|---|
| METR-LA | 0.4 | ASGC | 14.852174 | 2.0820484 | 0.38201331 | 0.035221819 | **2.9045068** | 0.95900002 | 0.1004291 | 0.029780414 |
| METR-LA | 0.4 | Direct-Strength | 21.451725 | 4.9339014 | 0.56745677 | 0.053237692 | 6.5055284 | 2.1294935 | N/A | N/A |
| METR-LA | 0.4 | Direct-Weight | N/A | N/A | 0.60104216 | 0.11362708 | 6.2079404 | 3.4555759 | N/A | N/A |
| METR-LA | 0.4 | Raw-GAT | 20.081579 | 5.4232086 | 0.53210681 | 0.06519069 | 4.8784861 | 2.6918569 | 0.1004291 | 0.029780414 |
| METR-LA | 0.4 | Visible-Ridge | 14.962033 | 2.5792396 | 0.39889661 | 0.060761749 | 3.1300075 | 0.97664647 | N/A | N/A |
| METR-LA | 0.7 | ASGC | 9.8632877 | 1.1474476 | 0.25732687 | 0.047300279 | **1.982975** | 0.46849799 | 0.10017936 | 0.025063934 |
| METR-LA | 0.7 | Direct-Strength | 10.785934 | 2.5327458 | 0.29720848 | 0.045289331 | 2.8690389 | 1.0166378 | N/A | N/A |
| METR-LA | 0.7 | Direct-Weight | N/A | N/A | 0.52987183 | 0.13205602 | 5.7797061 | 3.3473684 | N/A | N/A |
| METR-LA | 0.7 | Raw-GAT | 10.717417 | 2.5456052 | 0.30273467 | 0.064550855 | 2.8176325 | 0.58836596 | 0.10017936 | 0.025063934 |
| METR-LA | 0.7 | Visible-Ridge | 10.568009 | 1.3125007 | 0.28244445 | 0.030382813 | 2.5302802 | 0.77826257 | N/A | N/A |

### E5 budgets / METR-LA

[Full precision CSV](results/rebuttal/followup/METR-LA/e5_budget.csv)

| dataset | method | seed | candidate | parameters | seconds | train_loss | direct_hidden | direct_epochs | direct_lr |
|---|---|---|---|---|---|---|---|---|---|
| METR-LA | Direct-Strength | 2.0261202e+09 | 1 | 3331 | 2.5662053 | 0.5955736 | 30 | 150 | 0.005 |
| METR-LA | Direct-Strength | 2.0261202e+09 | 1 | 3331 | 3.4949941 | 0.7854327 | 30 | 150 | 0.005 |
| METR-LA | Direct-Strength | 2.0261202e+09 | 1 | 3331 | 3.2056042 | 0.5327099 | 30 | 150 | 0.005 |
| METR-LA | Direct-Weight | 2.0261202e+09 | 0 | 2233 | 0.8975136 | 0.012099011 | 24 | 80 | 0.005 |
| METR-LA | Direct-Weight | 2.0261202e+09 | 0 | 2233 | 0.7754914 | 0.012107693 | 24 | 80 | 0.005 |
| METR-LA | Direct-Weight | 2.0261202e+09 | 0 | 2233 | 0.7962641 | 0.012060574 | 24 | 80 | 0.005 |
| METR-LA | Visible-Ridge | N/A | N/A | 17 | N/A | N/A | N/A | N/A | N/A |

### E5 across-seed SD / METR-LA

[Full precision CSV](results/rebuttal/followup/METR-LA/e5_seed_sd.csv)

| dataset | ratio | method | E_c | E_w | E_x |
|---|---|---|---|---|---|
| METR-LA | 0.4 | Direct-Strength | 3.3517676 | 0.079821768 | 0.8964218 |
| METR-LA | 0.4 | Direct-Weight | N/A | 0.01757408 | 0.44370233 |
| METR-LA | 0.4 | Visible-Ridge | N/A | N/A | N/A |
| METR-LA | 0.7 | Direct-Strength | 0.54706679 | 0.0078485307 | 0.21935396 |
| METR-LA | 0.7 | Direct-Weight | N/A | 0.0074547656 | 0.37260211 |
| METR-LA | 0.7 | Visible-Ridge | N/A | N/A | N/A |

### E6 data sensitivity / METR-LA

[Full precision CSV](results/rebuttal/followup/METR-LA/e6_summary.csv)

| dataset | fraction | ratio | E_w_mean | E_w_std | E_x_mean | E_x_std |
|---|---|---|---|---|---|---|
| METR-LA | 0.25 | 0.4 | 0.38901453 | 0.014546091 | 3.0364702 | 0.21748934 |
| METR-LA | 0.25 | 0.7 | 0.25996813 | 0.0066724893 | 2.0289326 | 0.17734917 |
| METR-LA | 0.5 | 0.4 | 0.38125015 | 0.0062848031 | 2.885279 | 0.13001323 |
| METR-LA | 0.5 | 0.7 | 0.25509926 | 0.004336765 | 1.9542444 | 0.072089325 |
| METR-LA | 0.75 | 0.4 | 0.3814385 | 0.005172381 | 2.8978124 | 0.12932896 |
| METR-LA | 0.75 | 0.7 | 0.25623234 | 0.0033431263 | 1.9705049 | 0.051049552 |
| METR-LA | 1 | 0.4 | 0.38201331 | N/A | 2.9045068 | N/A |
| METR-LA | 1 | 0.7 | 0.25732687 | N/A | 1.982975 | N/A |

### E7 modularity / METR-LA

[Full precision CSV](results/rebuttal/followup/METR-LA/e7_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/followup/METR-LA/e7_paired.csv)

| dataset | ratio | method | E_c_mean | E_c_std | E_w_mean | E_w_std | E_x_mean | E_x_std | edge_mae_mean | edge_mae_std |
|---|---|---|---|---|---|---|---|---|---|---|
| METR-LA | 0.4 | ASGC | 14.852174 | 2.0820484 | 0.38201331 | 0.035221819 | 2.9045068 | 0.95900002 | 0.1004291 | 0.029780414 |
| METR-LA | 0.4 | GlobalMean | 14.127613 | 1.9327377 | 0.37301497 | 0.05136321 | 2.6413857 | 0.56141956 | 0.14901368 | 0.025407838 |
| METR-LA | 0.4 | GlobalMean+ASGC | 14.993162 | 2.171439 | 0.3730239 | 0.044893371 | 2.5642444 | 0.51670568 | 0.14901368 | 0.025407838 |
| METR-LA | 0.4 | LowRank | 18.503788 | 2.3471328 | 0.56401386 | 0.10309239 | 3.730616 | 0.70889379 | 0.13314333 | 0.024477062 |
| METR-LA | 0.4 | LowRank+ASGC | 14.947528 | 1.8048447 | 0.39770279 | 0.062888738 | 2.6157086 | 0.38787319 | 0.13314333 | 0.024477062 |
| METR-LA | 0.4 | NodeMean | 19.508451 | 1.538793 | 0.53630741 | 0.085714121 | 3.4808875 | 0.80919095 | 0.14745167 | 0.020145563 |
| METR-LA | 0.4 | NodeMean+ASGC | 15.122893 | 1.0601745 | 0.39390373 | 0.042302773 | 2.5204119 | 0.48220272 | 0.14745167 | 0.020145563 |
| METR-LA | 0.4 | Raw-GAT | 20.081579 | 5.4232086 | 0.53210681 | 0.06519069 | 4.8784861 | 2.6918569 | 0.1004291 | 0.029780414 |
| METR-LA | 0.7 | ASGC | 9.8632877 | 1.1474476 | 0.25732687 | 0.047300279 | 1.982975 | 0.46849799 | 0.10017936 | 0.025063934 |
| METR-LA | 0.7 | GlobalMean | 8.9553898 | 1.0789602 | 0.24944189 | 0.035911173 | 1.8340564 | 0.30423636 | 0.14972026 | 0.02908774 |
| METR-LA | 0.7 | GlobalMean+ASGC | 9.747782 | 1.0578145 | 0.25175046 | 0.040997263 | 1.8676566 | 0.38815546 | 0.14972026 | 0.02908774 |
| METR-LA | 0.7 | LowRank | 11.397552 | 1.3894265 | 0.31945762 | 0.073986158 | 2.7748101 | 0.96228751 | 0.13294595 | 0.017473682 |
| METR-LA | 0.7 | LowRank+ASGC | 9.6899941 | 0.80293556 | 0.25520415 | 0.038539286 | 1.9555384 | 0.39782399 | 0.13294595 | 0.017473682 |
| METR-LA | 0.7 | NodeMean | 10.326528 | 1.0504647 | 0.29260152 | 0.048080776 | 2.29268 | 0.53576334 | 0.14407803 | 0.026196674 |
| METR-LA | 0.7 | NodeMean+ASGC | 9.4568505 | 0.76510902 | 0.25109096 | 0.03708453 | 1.8312972 | 0.33456789 | 0.14407803 | 0.026196674 |
| METR-LA | 0.7 | Raw-GAT | 10.717417 | 2.5456052 | 0.30273467 | 0.064550855 | 2.8176325 | 0.58836596 | 0.10017936 | 0.025063934 |

### E9 development CV / METR-LA

[Full precision CSV](results/rebuttal/followup/METR-LA/e9_summary.csv)

| dataset | alpha | E_c_mean | E_c_std | E_w_mean | E_w_std | E_x_mean | E_x_std | edge_mae_mean | edge_mae_std |
|---|---|---|---|---|---|---|---|---|---|
| METR-LA | 0.01 | 12.560408 | 3.2398783 | 0.36000454 | 0.027661942 | 2.5357751 | 1.2203274 | 0.094758243 | 0.033114239 |
| METR-LA | 0.1 | 12.555614 | 3.2336973 | 0.35986021 | 0.027875655 | 2.5343223 | 1.219826 | 0.094758243 | 0.033114239 |
| METR-LA | 1 | 12.512144 | 3.1789918 | 0.3585582 | 0.02977898 | 2.5216828 | 1.2157311 | 0.094758243 | 0.033114239 |
| METR-LA | 10 | 12.302602 | 2.9605212 | 0.35240156 | 0.038081297 | 2.4747173 | 1.2085899 | 0.094758243 | 0.033114239 |
| METR-LA | 100 | 12.253482 | 2.8479465 | 0.35058502 | 0.0473439 | 2.4916956 | 1.3214092 | 0.094758243 | 0.033114239 |
| METR-LA | 1000 | 13.036293 | 2.9620324 | 0.37094606 | 0.065720969 | 2.7854307 | 1.6879138 | 0.094758243 | 0.033114239 |
| METR-LA | 10000 | 13.589087 | 3.045503 | 0.38574081 | 0.074163454 | 3.0069887 | 1.8368306 | 0.094758243 | 0.033114239 |

### E8 structured missingness

[Full precision CSV](results/rebuttal/followup/e8_summary.csv) · [Complete paired estimates, intervals and p-values](results/rebuttal/followup/e8_paired.csv)

| mechanism | ratio | training | method | E_c_mean | E_c_std | E_w_mean | E_w_std | E_x_mean | E_x_std | edge_mae_mean | edge_mae_std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Block | 0.4 | matched-mechanism | Direct-Strength | 5.7393922 | 1.184122 | 0.12159311 | 0.034569454 | 0.0068800385 | 0.00350892 | N/A | N/A |
| Block | 0.4 | matched-mechanism | Direct-Weight | N/A | N/A | 0.13407061 | 0.032878884 | 0.010034597 | 0.0063961881 | N/A | N/A |
| Block | 0.4 | paper-frozen | ASGC | 5.7996548 | 1.9304284 | 0.13370887 | 0.050002697 | 0.006309238 | 0.0046565046 | 0.15883405 | 0.022966677 |
| Block | 0.4 | paper-frozen | Raw-GAT | 5.3920454 | 1.442756 | 0.11532703 | 0.042664606 | 0.0061619349 | 0.0045195937 | 0.15883405 | 0.022966677 |
| Block | 0.4 | uniform-transfer | Direct-Strength | 5.937105 | 1.52048 | 0.12168668 | 0.037815637 | 0.0075012508 | 0.0052654126 | N/A | N/A |
| Block | 0.4 | uniform-transfer | Direct-Weight | N/A | N/A | 0.17109118 | 0.06832742 | 0.012409994 | 0.010171077 | N/A | N/A |
| Block | 0.55 | matched-mechanism | Direct-Strength | 4.3889854 | 1.007827 | 0.096026738 | 0.025809001 | 0.0058128161 | 0.0032016698 | N/A | N/A |
| Block | 0.55 | matched-mechanism | Direct-Weight | N/A | N/A | 0.10419227 | 0.027699164 | 0.007550773 | 0.0053684148 | N/A | N/A |
| Block | 0.55 | paper-frozen | ASGC | 3.5801061 | 1.2288026 | 0.081302134 | 0.031347126 | 0.0057263988 | 0.005107966 | 0.15459383 | 0.025122872 |
| Block | 0.55 | paper-frozen | Raw-GAT | 4.0196668 | 1.1885502 | 0.090486812 | 0.032755601 | 0.0051088447 | 0.0041927252 | 0.15459383 | 0.025122872 |
| Block | 0.55 | uniform-transfer | Direct-Strength | 4.3871747 | 1.1234762 | 0.094673396 | 0.028218086 | 0.0062569025 | 0.0041034951 | N/A | N/A |
| Block | 0.55 | uniform-transfer | Direct-Weight | N/A | N/A | 0.12587558 | 0.048904497 | 0.01035784 | 0.0080653236 | N/A | N/A |
| Block | 0.7 | matched-mechanism | Direct-Strength | 3.0008299 | 0.83662843 | 0.064752876 | 0.01994459 | 0.0044149703 | 0.0029059422 | N/A | N/A |
| Block | 0.7 | matched-mechanism | Direct-Weight | N/A | N/A | 0.078330098 | 0.02321061 | 0.0058307859 | 0.0047835852 | N/A | N/A |
| Block | 0.7 | paper-frozen | ASGC | 2.261432 | 0.72823887 | 0.04868793 | 0.018173376 | 0.0033469977 | 0.0023413281 | 0.15482053 | 0.027134622 |
| Block | 0.7 | paper-frozen | Raw-GAT | 2.7958163 | 0.81999743 | 0.06197037 | 0.020196915 | 0.0043491759 | 0.0031065718 | 0.15482053 | 0.027134622 |
| Block | 0.7 | uniform-transfer | Direct-Strength | 2.8538318 | 0.74832602 | 0.062148379 | 0.017084113 | 0.0046207336 | 0.0036356686 | N/A | N/A |
| Block | 0.7 | uniform-transfer | Direct-Weight | N/A | N/A | 0.088514696 | 0.027345315 | 0.0080699381 | 0.0080562668 | N/A | N/A |
| Target-biased | 0.4 | matched-mechanism | Direct-Strength | 5.5119042 | 1.5146343 | 0.10990403 | 0.03053426 | 0.0073667862 | 0.0068442029 | N/A | N/A |
| Target-biased | 0.4 | matched-mechanism | Direct-Weight | N/A | N/A | 0.12653954 | 0.037280209 | 0.011918049 | 0.012212608 | N/A | N/A |
| Target-biased | 0.4 | paper-frozen | ASGC | 4.6875094 | 1.1346039 | 0.099661819 | 0.029882092 | 0.0060389866 | 0.0066138046 | 0.15639931 | 0.02406352 |
| Target-biased | 0.4 | paper-frozen | Raw-GAT | 5.5929721 | 1.5384108 | 0.11689613 | 0.029615449 | 0.0058006945 | 0.0041395817 | 0.15639931 | 0.02406352 |
| Target-biased | 0.4 | uniform-transfer | Direct-Strength | 5.4434973 | 1.0046558 | 0.11293811 | 0.028246626 | 0.0077580626 | 0.0054831637 | N/A | N/A |
| Target-biased | 0.4 | uniform-transfer | Direct-Weight | N/A | N/A | 0.13864907 | 0.039818404 | 0.011064748 | 0.010360612 | N/A | N/A |
| Target-biased | 0.55 | matched-mechanism | Direct-Strength | 4.259201 | 0.94481591 | 0.087704152 | 0.019730542 | 0.0058619864 | 0.0051525818 | N/A | N/A |
| Target-biased | 0.55 | matched-mechanism | Direct-Weight | N/A | N/A | 0.099199929 | 0.038751782 | 0.01080008 | 0.011919836 | N/A | N/A |
| Target-biased | 0.55 | paper-frozen | ASGC | 3.5955937 | 0.67258749 | 0.075275629 | 0.01941117 | 0.004831812 | 0.00326427 | 0.15349036 | 0.023195839 |
| Target-biased | 0.55 | paper-frozen | Raw-GAT | 4.3305403 | 1.0861287 | 0.08847103 | 0.02771025 | 0.0051840667 | 0.003751943 | 0.15349036 | 0.023195839 |
| Target-biased | 0.55 | uniform-transfer | Direct-Strength | 4.1285811 | 0.81846493 | 0.087972073 | 0.021236918 | 0.006184474 | 0.0044451848 | N/A | N/A |
| Target-biased | 0.55 | uniform-transfer | Direct-Weight | N/A | N/A | 0.10376214 | 0.029570551 | 0.0094472159 | 0.0083683743 | N/A | N/A |
| Target-biased | 0.7 | matched-mechanism | Direct-Strength | 3.285858 | 0.84560897 | 0.068431518 | 0.018335375 | 0.0046969536 | 0.0040663292 | N/A | N/A |
| Target-biased | 0.7 | matched-mechanism | Direct-Weight | N/A | N/A | 0.083423729 | 0.030337146 | 0.0095866322 | 0.0097218159 | N/A | N/A |
| Target-biased | 0.7 | paper-frozen | ASGC | 2.6307234 | 0.73708843 | 0.055541879 | 0.019115618 | 0.0036089968 | 0.0028459015 | 0.1497872 | 0.029636375 |
| Target-biased | 0.7 | paper-frozen | Raw-GAT | 2.9170949 | 1.0024672 | 0.062074696 | 0.022652649 | 0.0039500997 | 0.0029234599 | 0.1497872 | 0.029636375 |
| Target-biased | 0.7 | uniform-transfer | Direct-Strength | 3.1581679 | 0.84468893 | 0.06772001 | 0.019633552 | 0.0046579991 | 0.0032967586 | N/A | N/A |
| Target-biased | 0.7 | uniform-transfer | Direct-Weight | N/A | N/A | 0.088901552 | 0.026432063 | 0.0084133025 | 0.0070054491 | N/A | N/A |
| Uniform | 0.4 | matched-mechanism | Direct-Strength | 5.453241 | 1.2401427 | 0.1088136 | 0.029568388 | 0.006177159 | 0.0044617251 | N/A | N/A |
| Uniform | 0.4 | matched-mechanism | Direct-Weight | N/A | N/A | 0.13948504 | 0.036664493 | 0.011367752 | 0.0078427899 | N/A | N/A |
| Uniform | 0.4 | paper-frozen | ASGC | 4.3163061 | 1.1485671 | 0.08857361 | 0.026337485 | 0.0054028127 | 0.0034628072 | 0.15993001 | 0.019241908 |
| Uniform | 0.4 | paper-frozen | Raw-GAT | 5.1140524 | 1.1434022 | 0.10499298 | 0.027976475 | 0.0061332125 | 0.0046892033 | 0.15993001 | 0.019241908 |
| Uniform | 0.4 | uniform-transfer | Direct-Strength | 5.453241 | 1.2401427 | 0.1088136 | 0.029568388 | 0.006177159 | 0.0044617251 | N/A | N/A |
| Uniform | 0.4 | uniform-transfer | Direct-Weight | N/A | N/A | 0.13948504 | 0.036664493 | 0.011367752 | 0.0078427899 | N/A | N/A |
| Uniform | 0.55 | matched-mechanism | Direct-Strength | 4.2478611 | 1.1210107 | 0.085250823 | 0.027926398 | 0.0050477397 | 0.0034224222 | N/A | N/A |
| Uniform | 0.55 | matched-mechanism | Direct-Weight | N/A | N/A | 0.10853891 | 0.022999886 | 0.0089500415 | 0.0068573271 | N/A | N/A |
| Uniform | 0.55 | paper-frozen | ASGC | 3.4441653 | 0.9541821 | 0.07184274 | 0.022388965 | 0.0045021832 | 0.0027793259 | 0.16261364 | 0.032849337 |
| Uniform | 0.55 | paper-frozen | Raw-GAT | 4.3015162 | 1.2791301 | 0.090210059 | 0.030046428 | 0.005138879 | 0.0039056969 | 0.16261364 | 0.032849337 |
| Uniform | 0.55 | uniform-transfer | Direct-Strength | 4.2478611 | 1.1210107 | 0.085250823 | 0.027926398 | 0.0050477397 | 0.0034224222 | N/A | N/A |
| Uniform | 0.55 | uniform-transfer | Direct-Weight | N/A | N/A | 0.10853891 | 0.022999886 | 0.0089500415 | 0.0068573271 | N/A | N/A |
| Uniform | 0.7 | matched-mechanism | Direct-Strength | 3.1790658 | 0.73699534 | 0.065654685 | 0.020480721 | 0.0039498428 | 0.0027858537 | N/A | N/A |
| Uniform | 0.7 | matched-mechanism | Direct-Weight | N/A | N/A | 0.08863217 | 0.019589844 | 0.0082045982 | 0.0067237147 | N/A | N/A |
| Uniform | 0.7 | paper-frozen | ASGC | 2.5853874 | 0.68142564 | 0.055978873 | 0.017858951 | 0.0030018462 | 0.0018178774 | 0.1588017 | 0.029030238 |
| Uniform | 0.7 | paper-frozen | Raw-GAT | 2.9839906 | 0.79417677 | 0.064170809 | 0.020442145 | 0.0038193802 | 0.0026206458 | 0.1588017 | 0.029030238 |
| Uniform | 0.7 | uniform-transfer | Direct-Strength | 3.1790658 | 0.73699534 | 0.065654685 | 0.020480721 | 0.0039498428 | 0.0027858537 | N/A | N/A |
| Uniform | 0.7 | uniform-transfer | Direct-Weight | N/A | N/A | 0.08863217 | 0.019589844 | 0.0082045982 | 0.0067237147 | N/A | N/A |
