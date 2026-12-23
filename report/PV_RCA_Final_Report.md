# PV-RCA: Final Project & Interactive System Report

**System Name:** PV-RCA – Intelligent Solar Power Fault Detection and Root-Cause Attribution  
**Subtitle:** Uncertainty-Aware Root-Cause Attribution of Anomalous Solar PV Power Events Using Unlabelled Data  
**Repository Root:** `pv_rca/`  

---

## 1. What We Are Doing (Project Objective & Complete Workflow)

Solar photovoltaic (PV) monitoring datasets frequently lack historical ground-truth fault labels while mixing true equipment failures with normal weather variability and benign sensor noise. **PV-RCA** addresses this by implementing a transparent, reproducible, **label-free detection and root-cause attribution pipeline** combined with **controlled synthetic fault benchmarking** and a **7-page interactive Streamlit dashboard**.

### End-to-End 12-Stage Pipeline (`run_all.py`)

`run_all.py` executes all 12 scripts in verified dependency order via fresh subprocess calls and halts immediately if any stage exits non-zero or misses expected output artifacts:

| Stage | Script | Purpose & Observed Key Results | Primary Outputs |
| :---: | :--- | :--- | :--- |
| **01** | `src/01_preprocess.py` | Cleans & left-joins Plant 1 generation (`68,778` rows, `22` inverters) and weather (`3,182` rows) on `(timestamp, plant_id)`, flags `weather_missing` (`4` rows), identifies candidate `dc_power_scaled = dc_power_raw / 10.0`, and computes `dt_minutes` and `is_daytime` (`irradiation > 0.02`). | `data/clean/plant1_merged.csv`, `data/clean/plant1_aggregated.csv`, `report/preprocessing_summary.txt` |
| **02** | `src/02_features.py` | Splits data chronologically (`60%/40%` by calendar date: 20 train days `2020-05-15`–`2020-06-03`, `39,406` rows; 14 test days `2020-06-04`–`2020-06-17`, `29,372` rows), fits training-only `P_STC = 1484.8474` (`gamma = -0.004`), computes `expected_dc`, `residual_pct`, `performance_ratio`, `power_loss`, `is_valid_physics` (`35,428` rows), and `15m`-guarded `dc_ramp_rate_per_hr`. | `data/clean/features.csv`, `report/feature_summary.txt` |
| **03** | `src/03_detect.py` | Fits 4 complementary detectors strictly on clean training data (`20,556` valid physics rows, `random_seed = 42`), combines flags via **2-of-4 consensus**, and groups runs (`>= 30` min, bridging at most one `15`-min gap) into **57 clean baseline events** (`43` train, `14` test `EVT_0044`–`EVT_0057`). | `data/clean/detector_flags.csv`, `data/clean/events.csv`, `report/detection_summary.txt` |
| **04** | `src/07_inject.py` | Overlays **70 non-overlapping synthetic fault windows** (`10` per category across 7 fault types, `seed = 42`) strictly inside the 14-day test split (`5,319` valid daytime injected rows) and recalculates dependent physics features without altering original columns. | `data/injected/injected_test_data.csv`, `data/injected/test_set_labels.csv`, `report/injection_summary.txt` |
| **05** | `src/detect_injected.py` | Re-applies the frozen clean-trained models to `injected_test_data.csv` with **zero label access**, producing **32 consensus test events** (`EVT_0001`–`EVT_0032`). | `data/injected/injected_detector_flags.csv`, `data/injected/injected_events.csv`, `results/injected_detection_summary.txt` |
| **06** | `src/04_fingerprint.py` | Computes 7-signal deviations relative to clean time-of-day (`HH:MM`) baselines, 2-SD chronological onset order, residual slope/shape (`STEP`: 12, `TRANSIENT`: 9, `UNCLEAR`: 7, `GRADUAL`: 4), and time-of-day (`MIDDAY`: 26, `MORNING`: 4, `AFTERNOON`: 2). Preserves missing AC/DC ratio on `EVT_0030` (`dc_power == 0`) as `NA` (`31` complete, `1` partial). | `results/fingerprints.csv`, `results/fingerprint_summary.txt` |
| **07** | `src/05_rootcause.py` | Builds a **13-node, 33-edge** NetworkX PV knowledge graph, scores physical signature rules across 7 causes, evaluates `statsmodels` Granger causality (`[start_time - 1h, end_time]`, `maxlag <= 4`, `alpha = 0.05`), and combines via `0.7 * Signature + 0.3 * Granger` (renormalized to `Signature` when Granger is `NA`). | `results/knowledge_graph.graphml`, `results/ranked_causes.csv`, `results/rootcause_summary.txt` |
| **08** | `src/06_confidence.py` | Runs cause-specific counterfactual restoration, **20 deterministic perturbation stability trials** (`+/-10%` thresholds + `+/-15m` shift), conformal `Q90 = 14.4063%` check, normalized ranking margin, composite confidence (`0.4*Stab + 0.3*EF + 0.3*Margin`), `HIGH`/`MEDIUM`/`UNKNOWN` decisions (`14 / 2 / 16`), and unit-safe maintenance recommendations (`units_verified = False`). | `results/diagnoses.json`, `results/counterfactual_results.csv`, `results/stability_experiments.csv`, `results/confidence_summary.txt` |
| **09** | `src/08_evaluate.py` | Evaluates strict 1-to-1 (`>= 50%` overlap) detection across all 5 detectors (`consensus` matches **11/70 = 15.7%**; `unm/day = 0.000`), separates 13 baseline-only + 1 hybrid + 18 new injected events, measures Top-1 (`81.8%`, `9/11`) and Top-2 (`90.9%`, `10/11`) attribution, and separates independent (`18`), circular (`9`), and unavailable (`5`) counterfactuals. | `results/detection_metrics.csv`, `results/attribution_metrics.csv`, `results/counterfactual_metrics.csv`, `results/evaluation_summary.txt` |
| **10** | `src/09_ablation.py` | Benchmarks detection ablations (`physics_only`: 8/70, `iforest_only`: 7/70, `autoencoder_only`: 9/70, `full_consensus_2of4`: 11/70, `group_only_supplementary`: 5/70) and attribution ablations (`signature_only`: `90.9%` Top-1, `signature_plus_granger`: `81.8%` Top-1, deterministic `random_baseline` `seed=42`, `1,000` trials: `14.3% +/- 10.2%` Top-1). | `results/ablation_results.csv`, `results/ablation_summary.txt` |
| **11** | `src/10_calibration.py` | Compares Original vs Circular-Aware Alternative (`(0.4/0.7)*Stab + (0.3/0.7)*Margin` on circular counterfactuals) across 5 reliability bins on `n = 11` matched events (Orig `ECE = 0.1940`, `Brier = 0.0931`; Alt `ECE = 0.2201`, `Brier = 0.1327`) and audits `UNKNOWN` decisions (`16` Orig -> `17` Alt). | `results/calibration_results.csv`, `results/calibration_summary.txt` |
| **12** | `src/11_visualize.py` | Renders 4 high-resolution (`300` DPI) publication-style PNG figures and structured scientific documentation. | `results/figures/fig1..fig4.png`, `results/figure_descriptions.txt` |

Every stage is validated (`report/*.txt`, `results/*_validation.txt`, `results/*_scientific_audit.txt`), and end-to-end re-execution of `run_all.py` (`350.41s`) reproduced identical SHA-256 digests across all 24 protected CSV, JSON, GraphML, and PNG files.

---

## 2. Technology Stack Used

| Layer / Role | Library / Tool | Verified Version | Specific Usage in PV-RCA |
| :--- | :--- | :---: | :--- |
| **Runtime Language** | Python | `3.11.9` (`3.10+`) | Modular `src/` pipeline scripts, dataclasses, `subprocess` orchestration (`run_all.py`), `hashlib` SHA-256 verification |
| **Data Engineering** | `pandas`, `numpy` | `pandas 2.3.3` | Time-series alignment, `15`-min gap detection, vectorized quantiles (`Q90`), deterministic random RNG (`default_rng(42)`) |
| **Anomaly Detection ML** | `scikit-learn` | `1.9.0` | `IsolationForest` (`n_estimators=200`, `contamination=0.02`), `MLPRegressor` `(16, 3, 16)` bottleneck autoencoder, `StandardScaler`, `SimpleImputer`, `Pipeline` |
| **Temporal Causal Testing** | `statsmodels` | `0.15.0` | `grangercausalitytests` testing whether `module_temp`, `irradiation`, and `ac_dc_ratio` Granger-predict event residuals up to lag 4 (`p < 0.05`) |
| **Knowledge Representation** | `networkx` | `3.6.1` | Directed PV causal graph (`13` nodes, `33` edges) exported to GraphML (`results/knowledge_graph.graphml`) |
| **Scientific Plotting** | `matplotlib` | `3.11.2` | Headless `Agg` backend generating `300` DPI figures (`fig1..fig4.png`) and inline charts inside Streamlit (`st.pyplot`) using an Okabe-Ito colorblind-safe palette |
| **Interactive Dashboard** | `streamlit` | `1.56.0` | 7-page read-only web UI (`app.py`), `.streamlit/config.toml` custom light+red theme, `@st.cache_data` loaders, and `AppTest` automated UI testing |

> **Dependency Note:** `requirements.txt` contains the exact 7 direct packages: `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `networkx`, `matplotlib`, `streamlit` (no `plotly` dependency was needed; all charts use Matplotlib cleanly).

---

## 3. How the Interactive Dashboard (`app.py`) Looks, Contains & Works

### Global Visual Design & Navigation Shell

* **Theme & Styling (`.streamlit/config.toml` + injected CSS in `apply_scientific_theme()`):**
  * **Primary Background:** Pure white (`#FFFFFF`) with light grey sidebar (`#F8F9FA` and `#E2E5E9` right border).
  * **Typography & Colors:** High-contrast dark text (`#111111` / `#4A4A4A`) paired with a **red primary accent (`#C62828`)** on top borders of `.pv-card` KPI cards, header left stripe, radio active highlights, and alert callouts.
  * **Status Badges:** Semantic color-coded pill badges: green (`HIGH`), amber (`MEDIUM`), and red (`UNKNOWN / NEEDS INVESTIGATION`).
* **Top Header Banner (`.pv-header`):**
  * **Title:** *PV-RCA – Intelligent Solar Power Fault Detection and Root-Cause Attribution*
  * **Subtitle:** *Uncertainty-Aware Root-Cause Attribution of Anomalous Solar PV Power Events.*
* **Left Sidebar Controls (Persistent Across All Pages):**
  1. **Navigation (`st.sidebar.radio`):** Switches smoothly between Pages 1–7.
  2. **Event Inspection Selector (`st.sidebar.selectbox`):** Lists all 32 sorted consensus event IDs (`EVT_0001`–`EVT_0032`) from `data/injected/injected_events.csv` and drives synchronized event inspection across **Page 4** and **Page 5**.
  3. **Scope Caption:** Reminds viewers that the dashboard is strictly read-only over saved outputs (`15.7%` consensus event coverage on `70` synthetic windows).
* **Caching & Error Resilience:** All CSV, JSON, and text reads go through `@st.cache_data`-decorated helpers (`load_csv_cached`, `load_diagnoses_cached`, `load_text_cached`) decoupled from UI rendering. Missing files trigger `_show_missing_error()` cleanly without crashing Streamlit.

---

### Page-by-Page Breakdown

#### Page 1 – Executive Overview
* **How it looks:** Top 6-column KPI card strip above a prominent red-bordered warning banner (`.pv-warn-box`), followed by a 2-column body (`1.45 : 1.0` split) containing a stacked 2-panel time-series figure on the left and a metrics table + diagnosis summary card on the right.
* **What it contains:**
  * **6 KPI Cards:** Total Observations (`68,778` total; test valid physics `14,872 / 29,372`), Detected Events (`32`: `13` baseline, `1` hybrid, `18` new+inj), Injected Windows (`70` across `7` categories), Consensus Coverage (`15.7% (11/70)`), Root-Cause Accuracy (`81.8%` Top-1, `90.9%` Top-2 on `n=11`), Confidence Status Distribution (`H:14 M:2 U:16` Original; `H:10 M:5 U:17` Alternative).
  * **Coverage Warning Banner:** Prominently states the `15.7%` (`11/70`) coverage ceiling and notes that 5 of 7 categories had `0/10` matched consensus events.
  * **Left Chart:** Clean Plant 1 AC power (`raw plant units*`) and dual-axis irradiance + module temperature (`deg C`) time series with a red dashed vertical line marking the chronological test split (`2020-06-04`) and an explicit caption noting unverified W vs kW power units.
  * **Right Panel:** 5-row Step 1 `detection_metrics.csv` summary table (`physics`, `group`, `iforest`, `autoencoder`, `consensus`) plus the **Latest Available Diagnosis Card** (`EVT_0032`: `Sensor_Fault`, `UNKNOWN / NEEDS INVESTIGATION`, `score=0.8125`, `margin=0.1231`, `units_verified=False`).
* **How it works:** Loads only `plant1_aggregated.csv`, selected columns of `features.csv` and `injected_detector_flags.csv`, `detection_metrics.csv`, `attribution_metrics.csv`, `calibration_results.csv`, `test_set_labels.csv`, and `diagnoses.json` on startup, computing all KPI counts directly from saved rows.

#### Page 2 – Data Exploration
* **How it looks:** Top 3-column interactive filter toolbar above a 5-card data-quality summary bar, a 3-subplot synchronized Matplotlib time-series figure (`AC Power`, `Irradiance`, `Module Temp`), and a collapsible raw-table expander at the bottom.
* **What it contains:**
  * **Data-Quality KPI Cards:** Filtered Plant Timestamps (`3,158` full span), Inverter Rows (`68,778` full; `35,428` valid physics), `weather_missing` count (`4` rows), Missing Ramp Rate count (`354` guarded non-`15m` gaps), and Clean Baseline Events (`57` total) falling inside the chosen dates.
  * **Charts & Tables:** Dynamically filtered time-series plots across May 15–Jun 17, 2020 plus expandable inspection tables for `plant1_aggregated.csv` and `data/clean/events.csv`.
* **How it works:** Users select a **Date Range** (`st.date_input`), **Dataset Split Filter** (`All`, `train`, `test`), and **Daytime Only** toggle (`is_daytime == True`). Filters mask both the plant-level series and inverter-level quality counters cleanly; an empty selection triggers a friendly warning instead of plotting errors.

#### Page 3 – Anomaly Detection
* **How it looks:** Top blue informational banner separating individual detectors from the 2-of-4 consensus, followed by a detector dropdown selector, an overall 5-detector comparison table, 5 KPI cards for the active detector, a 2-column chart row (`1.2 : 1.0`), an inverter multiselect filter, and flagged-timestamp explorer tables.
* **What it contains:**
  * **All-Detector Comparison Table:** Classifies `physics`, `group`, `iforest`, `autoencoder` as `Individual Detector` and `consensus` as `2-of-4 Consensus Ensemble`, showing observation Precision/Recall/F1, `1-to-1` matched counts, coverage %, and unmatched-events-per-day proxy.
  * **5 KPI Cards:** Flagged Observations, Obs Precision/Recall/F1, Detected Events (`51` physics, `40` group, `44` iforest, `86` AE, `32` consensus), Matched Injections (`/70`), and Unmatched Proxy Rate (`/day`).
  * **Left Chart:** Test-period median baseline trace of the detector-specific score (`residual_pct_injected`, `group_benchmark_dc`, `autoencoder_mse`, or `anomaly_votes`) overlaid with scatter points at flagged timestamps.
  * **Right Chart:** Overlapping histogram comparing event durations of Clean Baseline Test Events (`n=14`) vs Consensus Test Injected Events (`n=32`).
* **How it works:** Selecting any of the 5 entries in `DETECTOR_SPECS` dynamically updates the KPI cards, filters `injected_detector_flags.csv` by that detector's boolean flag (`is_anomaly`, `physics_flag`, `group_flag`, `iforest_flag`, or `autoencoder_flag`), redraws the score scatter plot, and lets users filter up to `500` flagged rows by `inverter_id` (plus full `32`-event consensus table when `consensus` is active).

#### Page 4 – Root-Cause Diagnosis
* **How it looks:** Synchronized header card displaying the selected event ID, inverter, time window, duration/shape/time-of-day, Top-1 cause, maintenance action, and Original vs Alternative status badges. Below sit 4 Top-1/Top-2/Top-3/Action KPI cards, a `1.3 : 1.0` chart-and-metadata split, and two full-width breakdown tables.
* **What it contains:**
  * **Left Chart (`ranked_causes.csv`):** Horizontal bar chart of all 7 candidate causes sorted top-to-bottom (`final_score`, with Top-1 in red, Top-2/3 in blue, others grey), black diamond markers for `signature_score`, and right-hand text annotations showing Granger evidence (`G=0.xx` or `G=NA`).
  * **Right Card (`fingerprints.csv` & `diagnoses.json`):** Chronological 2-SD onset order (`signal_deviation_order`), event shape (`STEP`/`GRADUAL`/`TRANSIENT`/`UNCLEAR`) + residual slope (`%/hr`) + recovery fraction, residual min/mean/max, fingerprint completeness, and raw loss impact tagged with `UNVERIFIED_POWER_HOUR`.
  * **Tables:** Full 7-row cause evidence table (ranks, scores, rule counts, `supporting_physical_evidence`) and the 7-signal physical fingerprint table comparing clean training baseline means against event mean/min/max, `%` deviation, direction, and onset timestamps.
* **How it works:** Changing the sidebar **Event Inspection Selector** immediately refreshes every card, plot, ranking row, and signal fingerprint from cached `fingerprints.csv`, `ranked_causes.csv`, `calibration_results.csv`, and `diagnoses.json`.

#### Page 5 – Confidence & Counterfactual Analysis
* **How it looks:** Top blue methodology notice clarifying that confidence scores are **heuristic composite indices (NOT calibrated probabilities)**, followed by the shared event header, 5 component KPI cards, a color-coded **Evidence Class Alert** (red warning for Circular Consistency, green success for Independent Non-Circular, amber warning for Unavailable `NA`), a `1.05 : 1.15` audit-table vs scatter-plot split, and an expandable 20-run stability & 32-event cohort table.
* **What it contains:**
  * **5 KPI Cards:** `Original Confidence` (`NA` if unavailable), `Alternative Confidence` (`(0.4/0.7)*Stab + (0.3/0.7)*Margin` on circular events), `Stability (20 Runs)` (`0.00`–`1.00`), `Explained Fraction`, and `Normalized Margin` + conformal `Q90 = 14.41%` abnormality check.
  * **Left Audit Table (`counterfactual_results.csv`):** Displays top-1 cause tested, restoration method, clean training baseline value, actual/expected/counterfactual power, observed loss, explained fraction, conformal residual vs `Q90`, and causal limitations.
  * **Right Cohort Summary & Plot:** Summary table from `counterfactual_metrics.csv` separating `INDEPENDENT_NON_CIRCULAR` (`n=18`), `CIRCULAR_CONSISTENCY_ONLY` (`n=9`), and `UNAVAILABLE` (`n=5`), plus a scatter plot of Original vs Alternative confidence across all 32 events with missing values plotted explicitly at `-0.05 (NA)` and the selected event circled in red.
  * **Expander:** Shows all 20 deterministic perturbation outcomes (`stability_experiments.csv`) for the selected event and the full 32-event `calibration_results.csv` audit table preserving `UNKNOWN / NEEDS INVESTIGATION`.
* **How it works:** Reads the selected event across `diagnoses.json`, `counterfactual_results.csv`, `counterfactual_metrics.csv`, `calibration_results.csv`, and `stability_experiments.csv`, dynamically highlighting circular downgrades (e.g., `EVT_0012`: `0.5000 MEDIUM` -> `0.2857 UNKNOWN`; `EVT_0020`, `EVT_0029`: `HIGH` -> `MEDIUM`) and `NA` unavailable counterfactuals (`EVT_0009`–`EVT_0011`, `EVT_0030`, `EVT_0032`).

#### Page 6 – Evaluation & Ablation
* **How it looks:** Top red-bordered `Scientific Scope Notice` banner above 4 clean horizontal tabs (`Detection Metrics & Per-Category`, `Root-Cause Attribution (n=11)`, `Detection & Attribution Ablation`, `Confidence Calibration & UNKNOWN`).
* **What it contains:**
  * **Tab 1:** Overall metrics across all 5 detectors (`n=14,872`; `Group n=14,738`) and consensus per-category detection table (`grid_curtailment=6/10`, `partial_shading=5/10`, other 5 categories `0/10`).
  * **Tab 2:** `attribution_metrics.csv` showing `81.8%` Top-1 / `90.9%` Top-2 (`n=11/70 = 15.7%` coverage), `90.0%` non-`UNKNOWN` accuracy (`n=10`), and explicit `NA` rows for the 5 unvalidated categories.
  * **Tab 3:** `ablation_results.csv` detection ablation (`physics_only`, `iforest_only`, `autoencoder_only`, `full_consensus_2of4`, plus `group_only_supplementary`) and attribution ablation (`signature_only`, `signature_plus_granger`, deterministic `random_baseline` `seed=42`, `1,000` trials: `14.3% +/- 10.2%` Top-1).
  * **Tab 4:** Overall `n=11` calibration summary (Orig vs Alt ECE/Brier), 5-bin calibration table with sample counts per bin (`n=0..4`), and decision-status summary across all 32 and matched 11 events.
* **How it works:** Renders structured, sortable read-only `st.dataframe` views directly from `detection_metrics.csv`, `attribution_metrics.csv`, `ablation_results.csv`, and `calibration_results.csv` with explicit sample denominators preserved.

#### Page 7 – Scientific Visualizations
* **How it looks:** Radio toggle (`Stacked High-Resolution View` vs `Tabbed View`) above full-width `300` DPI PNG figure displays (`fig1`–`fig4`), each accompanied by its scientific caption and a bottom expandable code-formatted panel showing the complete `results/figure_descriptions.txt`.
* **What it contains:**
  * `fig1_pv_power_environment.png`: Plant power, irradiance, module temp, and 4 aligned event/injection swimlanes.
  * `fig2_detection_comparison.png`: Observation-level vs event-level comparison & unmatched-per-day proxy.
  * `fig3_rootcause_attribution.png`: Overall & per-category attribution (with hatched `NA` bars for 5 zero-match categories) and all-32 rank distribution.
  * `fig4_confidence_counterfactual.png`: Score distributions (incl. separate `NA n=5` bar), status shifts, circular (`n=9`) vs independent (`n=18`) vs `NA` (`n=5`) counterfactuals, and `n=11` reliability diagram.
* **How it works:** Reads pre-generated PNGs from `results/figures/` and `results/figure_descriptions.txt` read-only via `@st.cache_data`. Users can inspect figures stacked vertically or switch via tabs without re-rendering Matplotlib plots.

---

## 4. Verification Summary & Scientific Limitations

* **Pipeline & Dashboard Validation:**
  * `python run_all.py`: **12/12 stages completed** in `350.41s` with `0` SHA-256 mismatches across all 24 protected files; fail-fast test confirmed immediate halt on Stage 1 failure (`results/integration_validation.txt`).
  * `streamlit run app.py` & `AppTest`: **7/7 pages loaded** cleanly with `0` exceptions and `0` errors across all 5 detectors and 6 audited events (`EVT_0001`, `EVT_0009`, `EVT_0012`, `EVT_0022`, `EVT_0024`, `EVT_0032`); live browser verified `http://localhost:8501` and confirmed `0` modifications to any protected artifact (`results/dashboard_validation.txt`).
* **Core Scientific Limitations Preserved Throughout:**
  1. **15.7% Consensus Event Coverage (`11/70`):** Frozen Phase 1 consensus thresholds miss gradual/mild categories (`soiling`, `string_degradation`, `sensor_fault`, `inverter_fault`, `environmental_transient`), leaving those 5 categories unvalidated (`NA`).
  2. **Small Matched Calibration Population (`n=11`):** ECE and Brier scores are unstable descriptive statistics and do not establish statistical calibration.
  3. **Heuristic Confidence Scores:** Confidence weights (`0.4 / 0.3 / 0.3` and circular-aware `0.4/0.7, 0.3/0.7`) are heuristic scores on `[0, 1]`, not calibrated posterior probabilities.
  4. **Circular Counterfactuals (`9/32` Events):** Algebraic identity (`explained_fraction = 1.0`) is flagged as consistency-only rather than independent causal validation.
  5. **Unverified Power Units & Synthetic Benchmark:** Raw Plant 1 CSV headers do not verify W vs kW (`units_verified = False`), and evaluation uses synthetic injections overlaid on 14 baseline-test days (`14` unlabelled baseline events).
