**Table 1. Mean errors over 20 synthetic test scenarios under uniform edge missingness.**

| Method | Missing-edge MAE | E<sub>c</sub> | E<sub>w</sub> | E<sub>x</sub> |
| --- | ---: | ---: | ---: | ---: |
| Raw-GAT | 0.1531 | 3.7426 | 0.0777 | 0.0050 |
| GlobalMean | 0̲.̲1̲4̲9̲7̲ | 3̲.̲6̲5̲4̲1̲ | 0̲.̲0̲7̲6̲6̲ | 0̲.̲0̲0̲4̲9̲ |
| NodeMean | **0.1493** | 3.9084 | 0.0861 | 0.0055 |
| ASGC | 0.1531 | **3.0947**<sup>*</sup> | **0.0668**<sup>*</sup> | **0.0043**<sup>*</sup> |

Bold and underline mark the lowest and second-lowest distinct errors, respectively, within each comparison. Exact ties share the same rank.

<sup>*</sup> The graph-level paired 95% bootstrap confidence interval for ASGC minus Raw-GAT lies entirely below zero (3,000 resamples).
MAE denotes mean absolute error. E<sub>c</sub>, E<sub>w</sub>, and E<sub>x</sub> denote in-strength, normalized-weight, and fused-signal errors.
