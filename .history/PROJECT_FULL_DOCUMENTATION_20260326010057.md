# IoT Intrusion Detection Research - Full Technical Documentation

## 1. Project Overview

This project implements a full machine learning and explainable AI pipeline for multi-class IoT attack detection using the RT_IOT2022 dataset. The workflow covers:

- data ingestion and preprocessing
- exploratory data analysis (EDA)
- benchmark training across 10 classifiers
- explainability with SHAP and LIME-ready infrastructure
- class-level feature overlap analysis via FOI (Feature Overlap Index)
- weighted similarity and clustering between attack classes

Primary implementation artifact:
- `iot-research.ipynb`

Supporting artifacts:
- `Data/RT_IOT2022.csv`
- `catboost_info/learn_error.tsv`
- `catboost_info/catboost_training.json`
- `requirements.txt`

---

## 2. What Was Implemented

### 2.1 End-to-end ML pipeline
- Imported full modeling stack: RandomForest, XGBoost, LightGBM, CatBoost, ExtraTrees, GradientBoosting, LogisticRegression, SVM, KNN, MLP.
- Preprocessed categorical fields (`proto`, `service`) with one-hot encoding.
- Encoded target (`Attack_type`) with LabelEncoder.
- Split train/test with class stratification.
- Scaled features via StandardScaler.

### 2.2 Evaluation system
- Computed Accuracy and macro-F1 for each model.
- Produced confusion matrices for all trained models.
- Tracked top-performing model family for explainability phase.

### 2.3 Explainability and class-relationship analysis
- Used SHAP TreeExplainer on XGBoost.
- Created ASFD (Average SHAP Feature Distribution) per class from correctly predicted instances.
- Built FOI matrix using top-K feature overlaps.
- Built weighted FOI with cosine similarity.
- Ranked top similar class pairs.
- Performed hierarchical clustering over weighted FOI.

---

## 3. Dataset Used

Dataset:
- `Data/RT_IOT2022.csv`

Measured profile from runtime:
- Rows: 123,117
- Columns: 85 (before dropping id-like column)
- Missing values: 0
- Target classes: 12

After preprocessing:
- Dropped `no` column
- Features before one-hot: 83
- Features after one-hot: 94
- Train shape: (98,493, 94)
- Test shape: (24,624, 94)

### 3.1 Class labels (encoded)
0 -> ARP_poisioning  
1 -> DDOS_Slowloris  
2 -> DOS_SYN_Hping  
3 -> MQTT_Publish  
4 -> Metasploit_Brute_Force_SSH  
5 -> NMAP_FIN_SCAN  
6 -> NMAP_OS_DETECTION  
7 -> NMAP_TCP_scan  
8 -> NMAP_UDP_SCAN  
9 -> NMAP_XMAS_TREE_SCAN  
10 -> Thing_Speak  
11 -> Wipro_bulb

### 3.2 Class imbalance evidence
Top counts (descending):
- DOS_SYN_Hping: 94,659
- Thing_Speak: 8,108
- ARP_poisioning: 7,750
- MQTT_Publish: 4,146
- NMAP_UDP_SCAN: 2,590
- NMAP_XMAS_TREE_SCAN: 2,010
- NMAP_OS_DETECTION: 2,000
- NMAP_TCP_scan: 1,002
- DDOS_Slowloris: 534
- Wipro_bulb: 253
- Metasploit_Brute_Force_SSH: 37
- NMAP_FIN_SCAN: 28

This is a highly long-tailed distribution and is central to both model behavior and failure analysis.

---

## 4. Cell-by-Cell Notebook Documentation

This maps every notebook cell to objective, implementation, and observed outcome.

### Cell 1
- Type: Code
- Purpose: Load all required libraries.
- Implementation: numpy/pandas, plotting libs, sklearn preprocess+metrics, ensemble/boosting models, SHAP, LIME, SMOTE, scipy stats, tqdm, warnings config.
- Output: "All libraries imported successfully".

### Cell 2
- Purpose: Load CSV and preview.
- Implementation: Read from absolute path in Data folder, print shape, head, and column names.
- Output: dataset shape confirmed.

### Cell 3
- Purpose: Define feature/target and remove irrelevant column.
- Implementation: drop `no`, set `Attack_type` as target.
- Output: feature/target shapes, unique class list, class count.

### Cell 4
- Purpose: Encode categorical network protocol/service fields.
- Implementation: one-hot encoding over `proto` and `service`.
- Output: new post-encoding feature shape.

### Cell 5
- Purpose: Target encoding and split/scale.
- Implementation: LabelEncoder, class-name mapping, stratified train-test split, StandardScaler fit/transform.
- Output: encoded class map, train/test dimensions, scaling confirmation.

### Cell 6
- Type: Markdown
- Purpose: EDA section delimiter.

### Cell 7
- Purpose: Global class distribution visualization.
- Implementation: seaborn countplot over target.
- Output: bar chart showing severe imbalance.

### Cell 8
- Purpose: Correlation map among high-variance features.
- Implementation: numeric-only subset, variance ranking, top-25 correlation heatmap.
- Output: heatmap revealing strong local relationships among top-variance features.

### Cell 9
- Purpose: Numeric sanity checks for top features.
- Implementation: print min/max/unique/dtype for selected top features.
- Output: descriptive diagnostics.

### Cell 10
- Purpose: Distribution diagnostics under high skew.
- Implementation: sample 20k rows, clean inf/nan, log1p transform, histogram plotting.
- Output: stabilized visual distributions; safer memory use.

### Cell 11
- Purpose: Class-wise spread diagnostics.
- Implementation: boxplots for top-variance features vs classes.
- Output: class separability patterns and outlier behavior.

### Cell 12
- Purpose: Dimensionality projection.
- Implementation: PCA (2 components) over scaled training set, scatter by class.
- Output: class overlap/separation visual map.

### Cell 13
- Purpose: Train first benchmark set (6 models).
- Implementation: RandomForest, XGBoost, LightGBM, CatBoost, ExtraTrees, GradientBoosting.
- Output: per-model Accuracy and macro-F1; results dictionary updated.

### Cell 14
- Purpose: Add additional benchmark models.
- Implementation: LogisticRegression, SVM, KNN, MLP.
- Output: additional metrics and result entries.

### Cell 15
- Purpose: Error-structure inspection.
- Implementation: confusion matrix for each model.
- Output: matrix plot for each classifier.

### Cell 16
- Purpose: Start explainability on chosen best model.
- Implementation: selects XGBoost model from results, TreeExplainer, sample=2000 SHAP computation.
- Output: SHAP computation success message.

### Cell 17
- Purpose: SHAP summary visualization.
- Implementation: convert sample to DataFrame with feature names; summary plot.
- Output: global feature-importance pattern.

### Cell 18
- Purpose: Correct-prediction filtering for robust class signatures.
- Implementation: compare y_true and y_pred over explainability sample.
- Output: sample size and correctly classified count.

### Cell 19
- Purpose: Build ASFD.
- Implementation: reshape SHAP tensor by class, mean absolute SHAP per class, store in dict.
- Output: SHAP shape validation, ASFD success, class coverage count.

### Cell 20
- Purpose: Detect classes missing from ASFD.
- Implementation: set difference between all encoded classes and ASFD keys.
- Output: missing class index and class name.

### Cell 21
- Purpose: FOI matrix.
- Implementation: top-K feature sets per class (K=10), overlap ratio between class pairs.
- Output: FOI matrix computed.

### Cell 22
- Purpose: FOI heatmap visualization.
- Implementation: seaborn heatmap over FOI matrix.
- Output: class overlap visual structure.

### Cell 23
- Purpose: Sensitivity to K.
- Implementation: repeat FOI for K in [5, 10, 15], report average overlap.
- Output: average FOI progression across K.

### Cell 24
- Purpose: Weighted FOI.
- Implementation: cosine similarity over ASFD vectors.
- Output: weighted FOI matrix computed.

### Cell 25
- Purpose: Weighted FOI heatmap.
- Implementation: coolwarm heatmap for cosine matrix.
- Output: similarity intensity map.

### Cell 26
- Purpose: Similarity ranking.
- Implementation: list all upper-triangle class pairs, sort by similarity.
- Output: top similar class-pair scores.

### Cell 27
- Purpose: Human-readable pair output.
- Implementation: map top pair indices to class names.
- Output: named similarity pairs.

### Cell 28
- Purpose: Class hierarchy exploration.
- Implementation: Ward linkage dendrogram over weighted FOI.
- Output: hierarchical clustering of attack classes.

### Cell 29
- Purpose: Global class similarity index.
- Implementation: mean weighted-FOI per class, sorted.
- Output: class-level average similarity ranking.

### Cell 30
- Purpose: Build quantitative baseline comparison for class-confusion explainability.
- Implementation: compare FOI (Jaccard top-K), SHAP cosine similarity, and SHAP rank-Spearman against pairwise confusion rates derived from confusion matrix.
- Output: `pair_df` and `corr_df` with method-level Spearman correlation and p-values.
- Insight: SHAP rank-Spearman shows the strongest positive confusion-tracking correlation among tested methods.

### Cell 31
- Purpose: Validate correlation significance with non-parametric permutation testing.
- Implementation: 2000 label permutations for each method and empirical p-value estimation.
- Output: `perm_df` with observed rho and permutation p-values.
- Insight: SHAP rank-Spearman remains statistically significant under permutation testing.

### Cell 32
- Purpose: Add uncertainty-aware evaluation for model metrics.
- Implementation: bootstrap 95% CI for Accuracy and Macro-F1 over all benchmark models.
- Output: `ci_df` with means and confidence intervals.
- Insight: XGBoost/CatBoost/RandomForest remain top with tight CIs; LightGBM has very low Macro-F1 with a narrow low interval in the single-split run.

### Cell 33
- Purpose: Test pairwise statistical significance vs selected best model.
- Implementation: McNemar tests comparing XGBoost against each competing model.
- Output: `mcnemar_df` with discordant counts and p-values.
- Insight: XGBoost is significantly better than LightGBM/LR/SVM/MLP/KNN, but not significantly better than CatBoost/RandomForest/ExtraTrees/GradientBoosting.

### Cell 34
- Purpose: Visualize method-vs-confusion relationships.
- Implementation: regression scatter panels for FOI/SHAP-cosine/SHAP-rank vs confusion-pair rate.
- Output: publication-style comparative figure.
- Insight: visually confirms stronger monotonic trend for SHAP rank than FOI-Jaccard in this dataset split.

### Cell 35
- Type: Markdown
- Purpose: Introduce publishability-upgrade section.

### Cell 36
- Purpose: Configure paper artifact export structure.
- Implementation: create `paper_outputs/`, `paper_outputs/plots/`, `paper_outputs/tables/`.
- Output: reproducible output locations for tables/figures.

### Cell 37
- Purpose: Multi-seed robustness study.
- Implementation: 5-seed retraining on selected model set; aggregate mean and std for Accuracy/Macro-F1.
- Output: `multi_seed_metrics_raw.csv`, `multi_seed_metrics_summary.csv`.
- Insight: top ensemble models are stable; LightGBM is highly unstable across seeds (large variance).

### Cell 38
- Purpose: Convert explainability comparison to retrieval metrics.
- Implementation: confusing-pair retrieval benchmark with Precision@k, Recall@k, NDCG@k.
- Output: `foi_baseline_topk_benchmark.csv`.
- Insight: FOI performs best at very small k (early ranking quality), while SHAP-rank improves coverage at larger k.

### Cell 39
- Purpose: Export benchmark visual summaries.
- Implementation: save multi-seed error-bar plot and benchmark bar plots.
- Output: `multi_seed_macro_f1_mean_std.png`, `foi_baseline_precision_at_k.png`, `foi_baseline_ndcg_at_k.png`.

### Cell 40
- Purpose: Compact diagnostics view for report writing.
- Implementation: display compact correlation/permutation/CI/McNemar tables.
- Output: concise reporting snapshots.

### Cell 41
- Purpose: Prediction-shape sanity check and McNemar correctness validation.
- Implementation: inspect prediction vector shapes for all models and verify corrected CatBoost flattening.
- Output: detected CatBoost shape `(n,1)` and corrected pairwise counts.
- Insight: fixed a hidden broadcasting issue that previously inflated one McNemar comparison.

### Cell 42
- Purpose: Final metrics snapshot for documentation sync.
- Implementation: recompute and display current single-split Accuracy/Macro-F1 from runtime `results`.
- Output: latest benchmark table used below.

---

## 5. Core Novelty (Strengthened, Evidence-Aligned)

The strongest publishable contribution is the **validated class-confusion explainability pipeline**, not a claim of a brand-new primitive metric in isolation.

### 5.1 Method novelty
1. ASFD class signatures are built only from correctly classified samples, reducing contamination from misclassification noise.
2. FOI + weighted FOI are used as complementary views: discrete top-K overlap and continuous cosine similarity.
3. Explainability outputs are tied to confusion behavior via quantitative tests (correlation, permutation significance, retrieval metrics), not only descriptive heatmaps.

### 5.2 Evaluation novelty
1. The notebook now includes direct baseline comparison against SHAP cosine and SHAP rank-similarity.
2. It reports inferential evidence (bootstrap CIs, McNemar tests) rather than only point metrics.
3. It includes robustness analysis over 5 seeds with exported raw and summary tables.

### 5.3 Practical novelty claim (recommended wording)
This work contributes a **reproducible framework for diagnosing class confusion using explainability signatures**, and demonstrates when FOI-style overlap is useful (early top-pair ranking) versus when SHAP-rank similarity is stronger (broader confusion tracking).

---

## 6. Experimental Results

### 6.1 Model benchmark table

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| XGBoost | 0.9982 | 0.9796 |
| CatBoost | 0.9979 | 0.9772 |
| RandomForest | 0.9985 | 0.9696 |
| GradientBoosting | 0.9979 | 0.9684 |
| MLP | 0.9965 | 0.9670 |
| KNN | 0.9965 | 0.9624 |
| ExtraTrees | 0.9985 | 0.9598 |
| LogisticRegression | 0.9921 | 0.9376 |
| SVM | 0.9940 | 0.9310 |
| LightGBM | 0.7502 | 0.1371 |

### 6.2 Explainability sample diagnostics
- SHAP tensor shape: (2000, 94, 12)
- Correctly classified in sample: 1997 / 2000
- ASFD built for 11 classes

### 6.3 FOI sensitivity
- Average FOI for K=5: 0.210
- Average FOI for K=10: 0.327
- Average FOI for K=15: 0.382

Interpretation: as K grows, classes share more top features on average, increasing overlap.

### 6.4 Top weighted-similarity class pairs (saved output)
- NMAP_FIN_SCAN <-> Thing_Speak: 0.711
- Metasploit_Brute_Force_SSH <-> NMAP_FIN_SCAN: 0.702
- ARP_poisioning <-> DOS_SYN_Hping: 0.599
- Metasploit_Brute_Force_SSH <-> Thing_Speak: 0.542
- ARP_poisioning <-> NMAP_XMAS_TREE_SCAN: 0.410

### 6.5 Multi-seed robustness (5 seeds)

From `paper_outputs/tables/multi_seed_metrics_summary.csv`:

| Model | Accuracy Mean | Accuracy Std | Macro-F1 Mean | Macro-F1 Std |
|---|---:|---:|---:|---:|
| XGBoost | 0.9985 | 0.0002 | 0.9682 | 0.0066 |
| RandomForest | 0.9985 | 0.0001 | 0.9653 | 0.0072 |
| CatBoost | 0.9979 | 0.0003 | 0.9634 | 0.0049 |
| ExtraTrees | 0.9986 | 0.0002 | 0.9597 | 0.0052 |
| LogisticRegression | 0.9915 | 0.0005 | 0.9301 | 0.0079 |
| LightGBM | 0.8388 | 0.1334 | 0.3968 | 0.1786 |

Interpretation:
- Top ensemble models are stable across seeds.
- LightGBM shows both weaker average performance and much higher variance, confirming instability.

### 6.6 Baseline comparison for confusion tracking (Cells 30-31)

Spearman correlation with confusion-pair rate:
- SHAP rank-Spearman: rho = 0.3057, p = 0.0232
- SHAP cosine: rho = 0.1869, p = 0.1718
- FOI Jaccard top-K: rho = -0.0661, p = 0.6315

Permutation test p-values:
- SHAP rank-Spearman: 0.0185
- SHAP cosine: 0.1669
- FOI Jaccard top-K: 0.6487

Interpretation:
- SHAP rank similarity is the strongest statistically supported method for broad confusion-risk tracking in this split.

### 6.7 Retrieval benchmark (Cell 38)

From `paper_outputs/tables/foi_baseline_topk_benchmark.csv`:
- At K=3, FOI has best Precision@K (0.333) and best NDCG@K (0.377).
- At K=10, SHAP-rank has best Precision@K (0.500), while FOI keeps stronger early-ranking NDCG behavior.

Interpretation:
- FOI is most useful as an early alert mechanism for top confusing pairs.
- SHAP-rank is better when broader top-K coverage is required.

### 6.8 Significance testing and uncertainty (Cells 32-33)

Bootstrap CI highlights:
- XGBoost Macro-F1: 0.9785, CI [0.9516, 0.9948]
- CatBoost Macro-F1: 0.9762, CI [0.9482, 0.9928]
- RandomForest Macro-F1: 0.9680, CI [0.9346, 0.9906]

Corrected McNemar findings:
- XGBoost significantly outperforms LightGBM/LR/SVM/MLP/KNN.
- XGBoost is **not significantly different** from CatBoost (p=0.3447), RandomForest (p=0.2812), ExtraTrees (p=0.3105), GradientBoosting (p=0.4404).

Interpretation:
- Claim should be "XGBoost is among the top statistically competitive models," not "uniquely best model." 

---

## 7. Where the Failure Happened

### 7.1 Failure signal #1: minority-class explainability gap
- Missing class indices: {4}
- Missing class name: Metasploit_Brute_Force_SSH

Reason:
- ASFD is constructed from correctly predicted samples per class.
- Extremely small class support (37 total rows in dataset) plus train/test split can yield no correct examples in sampled explainability slice.

Impact:
- One class excluded from ASFD/FOI analysis, reducing completeness of class-level interpretability.

### 7.2 Failure signal #2: LightGBM underperformance
- LightGBM Accuracy (current single-split run): 0.7502
- LightGBM Macro-F1 (current single-split run): 0.1371
- Many warnings: "No further splits with positive gain, best gain: -inf"

Reason candidates:
- highly imbalanced labels + sparse one-hot features
- weak gain opportunities for minority classes under current hyperparameters
- multi-class boundary complexity not captured under default split regime

Impact:
- large drop in macro-level fairness/per-class quality despite acceptable global accuracy.

### 7.3 Failure signal #3: hidden evaluation bug (fixed)

Issue:
- CatBoost predictions were produced as shape `(n,1)` while other models used `(n,)`.
- Direct boolean operations can broadcast incorrectly and distort pairwise significance counts.

Fix:
- Predictions are explicitly flattened to 1D in training loops using `np.asarray(...).reshape(-1)`.

Impact:
- Corrected McNemar comparisons and trustworthy significance interpretation.

---

## 8. How It Was Overcome

### What was already done in the notebook
1. Used stratified train-test split to preserve class proportions.
2. Evaluated many model families instead of relying on one algorithm.
3. Chose explainability on a strong non-linear model (XGBoost).
4. Added K-sensitivity to FOI for robustness checks.
5. Added weighted FOI (cosine) to avoid hard-overlap-only interpretation.

### Practical mitigation strategy (next-iteration improvements)
1. Use class-weighted loss or focal-style objective for minority classes.
2. Apply SMOTE/ADASYN selectively on train split (currently imported but not integrated).
3. Increase explainability sampling with stratified per-class sampling (not first-N slice).
4. Use class-wise threshold tuning and per-class calibration.
5. Tune LightGBM parameters (`num_leaves`, `min_data_in_leaf`, `feature_fraction`) to reduce split-gain collapse.

---

## 9. CatBoost Training Artifact Evidence

From `catboost_info/learn_error.tsv`:
- observed MultiClass loss steadily decreases from 0.1926848777 (iter 0) to 0.006042273346 (iter 62 in saved tail).

From `catboost_info/catboost_training.json`:
- iteration_count metadata indicates 100 iterations configured
- saved tail confirms continued monotonic improvement through logged iterations

Interpretation:
- CatBoost converges smoothly and matches strong benchmark performance (0.9979 accuracy, 0.9772 macro-F1).

---

## 10. Project Strengths and Limitations

### Strengths
- Broad model benchmark, not single-model claim.
- Strong macro-F1 from top candidates (XGBoost/CatBoost).
- Clear explainability design linked to class-wise behavior.
- Additional structural analysis (FOI + weighted FOI + clustering).

### Limitations
- Class imbalance is severe; minority classes remain fragile.
- One class missing from ASFD in explainability slice.
- LightGBM default setup is not robust for this feature-label regime.
- Some notebook cells rely on state from prior cells (e.g., top5_features), making reproducibility sensitive to execution order.

---

## 11. Reproducibility Notes

- Main pipeline is in `iot-research.ipynb`.
- Dependencies listed in `requirements.txt`.
- Absolute CSV path is used in notebook; for portability, replace with relative path (`Data/RT_IOT2022.csv`).
- Ensure cells are run top-to-bottom in sequence.

---

## 12. Final Conclusion

This project successfully delivers a high-performing IoT attack detection system and extends it with a meaningful class-relationship explainability framework. The strongest novelty is the transition from pure predictive scoring to interpretable inter-class feature-overlap analysis.

Even with excellent overall performance, the notebook correctly exposes real-world weakness points:
- minority-class coverage gaps
- algorithm-specific fragility (LightGBM in this setup)

That combination of high performance + transparent failure analysis makes the project scientifically stronger and more practical for cybersecurity deployment discussions.

---

## 13. Exported Plot Files and Insights

All requested plots were exported as PNG files into the `plots/` directory.

### 13.1 Plots we already used in the notebook (now exported)

| Plot | File name | Key insight |
|---|---|---|
| Class distribution countplot | `plots/class_distribution.png` | Confirms severe long-tail imbalance; DOS_SYN_Hping dominates while rare attacks have very low support. |
| Class distribution (log-scale) | `plots/class_distribution_log_scale.png` | Makes minority classes visible and quantifies imbalance spread more clearly than linear scale. |
| Top-variance correlation heatmap | `plots/top25_correlation_heatmap.png` | Shows feature clusters with high correlation, indicating redundant or tightly coupled network behavior signals. |
| Log-transformed feature distributions (top 5) | `plots/log_distributions_top5_features.png` | Demonstrates heavy skew in raw features and validates log-transform usefulness for stable visualization. |
| Class-wise boxplots (top 3 features) | `plots/boxplots_top3_features_by_class.png` | Highlights class separability and outlier behavior per feature; some classes overlap strongly, others are separable. |
| PCA 2D class projection | `plots/pca_2d_class_projection.png` | Reveals partial class separation with overlap regions, consistent with confusion-risk among similar classes. |

### 13.2 Additional plots added for results and model comparison

| Plot | File name | Key insight |
|---|---|---|
| Model accuracy comparison (bar) | `plots/model_accuracy_comparison.png` | RandomForest and ExtraTrees are top in pure accuracy; LightGBM is a clear outlier on the low side. |
| Model macro-F1 comparison (bar) | `plots/model_macrof1_comparison.png` | XGBoost and CatBoost lead on class-balanced performance; LightGBM drops heavily, exposing fairness/per-class weakness. |
| Accuracy vs macro-F1 scatter | `plots/model_accuracy_vs_macrof1_scatter.png` | Separates models with strong global score and strong class balance; helps pick robust models, not just highest accuracy. |
| Model metrics heatmap | `plots/model_metrics_heatmap.png` | Gives quick, side-by-side ranking view for both metrics and makes trade-offs immediately visible. |

### 13.3 New statistical and publishability plots

| Plot | File name | Key insight |
|---|---|---|
| Method vs confusion Spearman rho | `paper_outputs/plots/method_confusion_spearman_rho.png` | SHAP rank-similarity has the strongest positive correlation with confusion-pair rate. |
| Permutation significance bar | `paper_outputs/plots/method_permutation_significance.png` | Confirms SHAP-rank significance (`p < 0.05`) while other methods are not significant in this split. |
| Top-model bootstrap CI | `paper_outputs/plots/top_models_bootstrap_macrof1_ci.png` | Shows high-performing models are clustered with overlapping uncertainty intervals. |
| XGBoost McNemar delta | `paper_outputs/plots/xgboost_mcnemar_delta.png` | Visualizes where XGBoost has true pairwise advantage and where differences are marginal. |
| FOI baseline heatmaps | `paper_outputs/plots/foi_baseline_benchmark_heatmaps.png` | Contrasts Precision@K and NDCG@K behavior across FOI and SHAP baselines. |

### 13.4 Why these added plots matter

1. They make model selection decision-ready by showing both global and class-balanced performance.
2. They visually justify choosing XGBoost/CatBoost for explainability phase.
3. They provide clearer evidence of failure mode in LightGBM than a metrics table alone.
4. They improve report readability for presentations, papers, and reviewer discussions.

---

## 14. Reviewer Criticisms: Implementation Status

The notebook now includes a dedicated reviewer-validation block to quantitatively address rejection risks.

### 14.1 Novelty strength and FOI usefulness

Implemented in notebook:
1. Baseline comparison against alternative similarity methods (SHAP cosine and SHAP-rank Spearman).
2. Quantitative test of each method against empirical confusion-pair rates.
3. Permutation test for significance of confusion-tracking correlations.

Purpose:
- This directly answers "is FOI better/useful than common alternatives?" using measurable correlation and p-values.

### 14.2 Missing baseline comparisons

Implemented in notebook:
1. FOI (top-K overlap) vs SHAP cosine vs SHAP rank-similarity side-by-side.
2. Visual regression plots for all three methods against confusion risk.

Purpose:
- Moves the method from descriptive-only to benchmarked methodology.

### 14.3 Statistical validation

Implemented in notebook:
1. Bootstrap 95% confidence intervals for Accuracy and Macro-F1 for all models.
2. Paired McNemar significance tests comparing XGBoost versus other models.

Purpose:
- Adds inferential evidence (variance and significance), not only point estimates.

### 14.4 Single-dataset generalization limitation

Implemented in notebook:
1. Automatic dataset-count check in `Data/` and warning if fewer than 2 CSV files are available.

Current status:
- This criticism is only partially resolvable in current workspace.
- Full external-validity proof still requires adding at least one additional public IoT IDS dataset and repeating the same pipeline.

### 14.5 Additional reproducibility fix applied

Notebook fix:
- Added explicit `top5_features` definition before its first use to prevent execution-order failure.

---

## 15. Publishability Upgrade Block (Implemented)

A new section was added in the notebook to strengthen paper readiness with quantitative robustness and retrieval-based validation.

### 15.1 What was added

1. Multi-seed robustness evaluation (5 seeds) across core models.
2. FOI-vs-baseline benchmark using confusion-pair retrieval metrics.
3. Automatic export of manuscript-ready tables and figures.
4. Auto-generated summary text file for quick insertion into paper draft.

### 15.2 Output artifacts generated by the new block

Tables (`paper_outputs/tables/`):
- `multi_seed_metrics_raw.csv`
- `multi_seed_metrics_summary.csv`
- `foi_baseline_topk_benchmark.csv`

Figures (`paper_outputs/plots/`):
- `multi_seed_macro_f1_mean_std.png`
- `foi_baseline_precision_at_k.png`
- `foi_baseline_ndcg_at_k.png`

Text summary (`paper_outputs/`):
- `publishability_upgrade_summary.txt`

### 15.3 Why this improves acceptance chances

1. Converts single-run claims into robustness evidence (mean and variance across seeds).
2. Converts FOI usefulness from descriptive narrative to retrieval-based quantitative evaluation.
3. Produces direct paper-ready artifacts to reduce reporting gaps and reviewer skepticism.