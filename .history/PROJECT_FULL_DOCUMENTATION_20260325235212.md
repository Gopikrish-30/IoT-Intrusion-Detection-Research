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

---

## 5. Core Novelty of This Project

The core novelty is not just high classification accuracy; it is the integrated class-level explainability framework:

1. Build per-class SHAP signatures only from correctly classified examples (ASFD).
2. Quantify overlap between class signatures via FOI and weighted FOI.
3. Analyze inter-class confusion risk structurally (top similar pairs + clustering), not only by confusion matrix counts.

In short: the project moves from "which model is best" to "why classes are separable or confusable at feature level".

---

## 6. Experimental Results

### 6.1 Model benchmark table

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| RandomForest | 0.9985 | 0.9696 |
| XGBoost | 0.9982 | 0.9796 |
| LightGBM | 0.9254 | 0.5086 |
| CatBoost | 0.9979 | 0.9772 |
| ExtraTrees | 0.9985 | 0.9598 |
| GradientBoosting | 0.9979 | 0.9684 |
| LogisticRegression | 0.9921 | 0.9376 |
| SVM | 0.9940 | 0.9310 |
| KNN | 0.9965 | 0.9624 |
| MLP | 0.9965 | 0.9670 |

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
- LightGBM Accuracy: 0.9254
- LightGBM Macro-F1: 0.5086
- Many warnings: "No further splits with positive gain, best gain: -inf"

Reason candidates:
- highly imbalanced labels + sparse one-hot features
- weak gain opportunities for minority classes under current hyperparameters
- multi-class boundary complexity not captured under default split regime

Impact:
- large drop in macro-level fairness/per-class quality despite acceptable global accuracy.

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

### 13.3 Why these added plots matter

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