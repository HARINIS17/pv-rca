# PV-RCA: Intelligent Solar Power Fault Detection and Root-Cause Attribution

**Project Title:** Uncertainty-Aware Root-Cause Attribution of Anomalous Solar PV Power Events  
**Dashboard Application:** PV-RCA – Intelligent Solar Power Fault Detection and Root-Cause Attribution  

---

## 1. Project Abstract

Solar photovoltaic (PV) monitoring deployments routinely generate multivariate generation and weather telemetry without accompanying historical fault labels, making supervised fault classification brittle while standard single-threshold alerting conflates weather fluctuations with equipment degradation. **PV-RCA** presents a reproducible, modular, uncertainty-aware anomaly detection and root-cause attribution pipeline evaluated on real Plant 1 utility PV telemetry (`68,778` inverter-level observations across `22` inverters spanning `34` days) augmented with `70` controlled synthetic fault injections across seven fault mechanisms. Without ever exposing ground-truth labels to detection or diagnostic modules, the system couples a 2-of-4 consensus ensemble (`Physics`, `Group Benchmark`, `Isolation Forest`, `MLP Autoencoder`), chronological 7-signal physical fingerprinting, a `13`-node NetworkX photovoltaic knowledge graph, lag-bounded `statsmodels` Granger causality tests, cause-specific counterfactual restoration, `20`-run threshold/window perturbation stability, and conformal residual calibration (`Q90 = 14.4063%`). On frozen Phase 1 thresholds, the consensus detector achieves **15.7% (`11/70`)** strict 1-to-1 (`>= 50%` overlap) event detection coverage (`5/10` partial shading, `6/10` grid curtailment; `0/10` across the other five categories) with `0.000` unmatched new events/day; on those `11` matched consensus events, root-cause attribution reaches **81.8% (`9/11`) Top-1** and **90.9% (`10/11`) Top-2** accuracy (`90.9%` signature-only Top-1 vs `14.3% +/- 10.2%` 1,000-trial random baseline). Five categories remain unvalidated (`NA`), `9/32` counterfactual restorations are flagged as mathematically circular consistency checks, and all outputs are exposed through an immutable `run_all.py` orchestrator, `pytest` validation suite, and a 7-page read-only Streamlit dashboard.

## 2. Problem Statement

Operational PV monitoring platforms suffer from three coupled gaps:
1. **Unlabelled Baseline Data:** Inverter and weather streams rarely include verified historical fault ground truth, preventing direct supervised classifier training and contaminating historical data with unlabelled pre-existing trips (`14` baseline test anomalies observed in Plant 1).
2. **Opaque Multi-Cause Ambiguity:** Single univariate residual thresholds trigger during transient clouds or sensor drifts without separating DC-side obstructions, AC inverter derating, grid curtailment, or irradiance sensor bias, and do not rank competing root causes with physical traceability.
3. **Overconfident Automation Without Uncertainty Awareness:** Rule or ML predictors typically emit hard fault labels even when observations are borderline, short, zero-DC tripped, or supported only by algebraically circular checks—creating hazardous false maintenance dispatches.

## 3. Project Objectives

1. Engineer deterministic, gap-safe physics features trained strictly on chronological baseline observations (`train` split only).
2. Combine four heterogeneous detectors via a conservative 2-of-4 consensus rule to suppress single-detector false alarms.
3. Construct an independent label-free diagnostic pipeline spanning event fingerprinting, NetworkX causal graph scoring, and temporal Granger causality evidence.
4. Quantify counterfactual power restoration, `20`-run perturbation stability, normalized score margins, and conformal abnormality (`Q90`) to assign conservative `HIGH`, `MEDIUM`, or `UNKNOWN / NEEDS INVESTIGATION` operational decisions.
5. Benchmark the end-to-end system transparently on `70` controlled test fault injections (`7` categories), separate baseline/hybrid events, conduct detector/attribution ablations, analyze small-sample calibration (`n=11`) including circular-aware reweighting, generate publication-quality figures, and deliver a complete 7-page Streamlit application and `pytest` verification suite.

## 4. Existing System Limitations

Conventional thresholding and single-model PV monitoring baselines exhibit critical weaknesses:
- **Single-Signal Blind Spots:** Physics-only residual rules detect DC drops such as `partial_shading` (`8/10`) but completely miss AC-only `grid_curtailment` (`0/10`) because DC power tracks irradiance normally.
- **High False-Alarm Noise in Pure ML Detectors:** Unconstrained neural reconstruction models (`autoencoder_only`) flag rapid weather/ramp shifts (`48` unmatched events, `3.429/day` proxy), overwhelming operators.
- **Lack of Abstention & Causal Auditing:** Standard pipelines lack an explicit `UNKNOWN / NEEDS INVESTIGATION` abstention class when counterfactual losses are unavailable (`dc_power == 0` or negative denominator) or when candidate scores tie.

## 5. Proposed System

PV-RCA resolves these gaps using a three-phase decoupled architecture:
- **Phase 1 (Unsupervised Baseline & Consensus Detection):** Clean-data ingestion, training-only `P_STC` estimation, 4-detector training (`20,556` valid training rows), 2-of-4 voting, and event grouping (`>= 30` min, max `1` missing `15`-min slot bridged).
- **Phase 2 (Label-Free Root-Cause Attribution & Uncertainty Quantification):** 7-signal physical fingerprinting vs clean `HH:MM` baselines, NetworkX PV causal graph + rule weights, Granger predictor testing, counterfactual loss restoration, 20-trial perturbation stability, conformal `Q90` check, and explicit circularity tracking.
- **Phase 3 (Scientific Benchmarking, Calibration, Visualization & Dashboard):** Strict `>= 50%` 1-to-1 matching on `70` synthetic test injections, baseline vs hybrid separation, component ablations, Original vs Circular-Aware calibration, 4 `300` DPI figures, `17` automated `pytest` tests, `12`-stage `run_all.py`, and a 7-page read-only Streamlit dashboard.

## 6. System Architecture

```text
[Raw Plant 1 CSVs] -> 01_preprocess -> 02_features -> 03_detect (57 baseline events)
                                                           |
                                                           v
[70 Synthetic Faults (test only)] <- 07_inject <-----------+
         |
         v (Zero label access downstream)
detect_injected (32 consensus events) -> 04_fingerprint -> 05_rootcause -> 06_confidence
                                                                               |
         +---------------------------------------------------------------------+
         v
08_evaluate -> 09_ablation -> 10_calibration -> 11_visualize (4 PNGs)
                                                      |
                                                      v
                                    app.py (7-page Streamlit Dashboard)
```

## 7. Technology Stack

| Layer | Technologies & Verified Versions | Role |
| :--- | :--- | :--- |
| Runtime & CLI | Python `3.11.9` (`3.10+`), `argparse`, `subprocess`, `hashlib` | Modular scripts, `run_all.py` orchestration & SHA-256 verification |
| Data Engineering | `pandas 2.3.3`, `numpy 2.4.6` | Time-grid alignment, rolling stats, vectorized `Q90`, fixed-seed `default_rng(42)` |
| ML Anomaly Detection | `scikit-learn 1.9.0` | `IsolationForest`, `MLPRegressor` `(16,3,16)`, `StandardScaler`, `SimpleImputer` |
| Statistical & Graph | `statsmodels 0.15.0`, `networkx 3.6.1` | `grangercausalitytests`, directed GraphML causal graph (`13` nodes, `33` edges) |
| Visualization | `matplotlib 3.11.2` (`Agg`) | `300` DPI PNG figures (`fig1`–`fig4`) + Streamlit plots |
| Interactive Dashboard | `streamlit 1.56.0` | 7-page white/dark/red UI (`app.py`, `.streamlit/config.toml`), `@st.cache_data`, `AppTest` |
| Testing & Reporting | `pytest 9.1.1`, `python-docx 1.2.0`, `python-pptx`, `pypdf 6.16.2` | 17 automated validation tests, DOCX report, PPTX slide deck |

## 8. Dataset Description

- **Source Files (`data/raw/`):** `Plant_1_Generation_Data.csv` (`68,778` inverter rows across `22` inverters) and `Plant_1_Weather_Sensor_Data.csv` (`3,182` plant-level weather rows; `SOURCE_KEY = HmiyD2TTLFNqkNe`). Note: `Plant_2_*.csv` files are stored in `data/raw/` and untouched.
- **Temporal Span:** `2020-05-15 00:00:00` to `2020-06-17 23:45:00` at nominal `15`-minute intervals (`3,158` unique plant timestamps).
- **Split Design (`60% / 40%` by calendar date):**
  - `train`: `2020-05-15` to `2020-06-03` (`20` days, `39,406` rows, `20,556` `is_valid_physics` rows)
  - `test`: `2020-06-04` to `2020-06-17` (`14` days, `29,372` rows, `14,872` `is_valid_physics` rows)
- **Unit Note:** Raw `Plant_1_Generation_Data.csv` headers do not verify W vs kW (`DC_POWER` was `~10.22x` `AC_POWER`); `dc_power_scaled = dc_power_raw / 10.0` restores physical scaling (`0.9785` AC/DC ratio), while `units_verified = False` is strictly preserved across all energy-loss reporting.

## 9. Data Preprocessing (`src/01_preprocess.py`)

- Standardizes timestamps, preserves `dc_power_raw` alongside `dc_power_scaled = dc_power_raw / 10.0`, verifies `0` duplicate `(timestamp, inverter_id)` keys, left-joins weather telemetry on `(timestamp, plant_id)` flagging `4` missing weather records (`2020-06-03 14:00:00`, `weather_missing = True`), computes per-inverter step intervals `dt_minutes` (`332` non-`15`m gaps up to `540` min), marks `is_daytime = irradiation > 0.02` (`35,428` daytime rows), and exports both inverter-level `plant1_merged.csv` and plant-sum `plant1_aggregated.csv`.

## 10. Feature Engineering (`src/02_features.py`)

- Fits `P_STC = 1484.8474` strictly on valid positive-power daytime training rows (`n = 20,540`) as the median ratio against irradiance-temperature factor `(G / 1.0) * (1 + (-0.004) * (T_mod - 25.0))` (matching OLS reference `1485.4319`).
- Computes `expected_dc`, `residual = dc_power_scaled - expected_dc`, `power_loss = max(expected_dc - dc_power_scaled, 0)`, `is_valid_physics` (`weather_missing == False` & `is_daytime == True` -> `35,428` rows), clipped `residual_pct` and `performance_ratio`, and consecutive-`15`-min guarded `dc_ramp_rate_per_hr` (`354` NaNs preserved across gaps).

## 11. Anomaly Detection Algorithms (`src/03_detect.py`, `src/detect_injected.py`)

All four detectors fit exclusively on clean training `is_valid_physics` rows (`n = 20,556`, `random_seed = 42`):
1. **Physics Residual (`physics_flag`):** `|residual_pct| > train_mean + 3 * train_std` = `28.7921%`.
2. **Group Peer Benchmark (`group_flag`):** Peer median DC per `100 W/m2 x 5 C` bin (`58` sufficient bins, `>= 20` samples); flags deviations `> 3 * train_std` (`215.5654`). Missing on `132` unseen/insufficient test rows (`NA`, never fabricated).
3. **Isolation Forest (`iforest_flag`):** `Pipeline(SimpleImputer, StandardScaler, IsolationForest(contamination=0.02, n_estimators=200))` over 6 physical features (`irradiation`, `module_temp`, `dc_power_scaled`, `ac_power`, `performance_ratio`, `dc_ramp_rate_per_hr`).
4. **Autoencoder (`autoencoder_flag`):** `Pipeline(SimpleImputer, StandardScaler, MLPRegressor(hidden_layer_sizes=(16, 3, 16), max_iter=300))` stopped at `60` iterations; threshold at 99th training MSE percentile (`0.065621`).
- **2-of-4 Consensus (`is_anomaly`):** Triggered where `anomaly_votes >= 2`; runs grouped per inverter into events (`>= 30` min, bridging at most one normal `15`-min slot): **`57` clean baseline events** (`43` train, `14` test) and **`32` test-injected events** (`EVT_0001`–`EVT_0032`).

## 12. Fault Injection Methodology (`src/07_inject.py`)

- Overlays `70` non-overlapping synthetic fault windows (`10` per category, `seed = 42`) across all `22` inverters strictly inside the test split (`10,146` rows; `5,319` valid daytime rows) without altering any existing baseline column or overlapping the `14` baseline test events.
- Categories & durations: `soiling` (`10080`–`14400` min mild gradual DC/AC drift), `partial_shading` (`60`–`150` min sharp DC/AC loss), `inverter_fault` (`60`–`240` min AC conversion drop), `string_degradation` (`1440`–`2880` min sustained DC/AC drop), `sensor_fault` (`120`–`300` min irradiance bias leaving DC/AC unchanged), `grid_curtailment` (`60`–`180` min flat AC cap with normal DC), and `environmental_transient` (`15`–`30` min synchronous irradiance + power dip).

## 13. Event Fingerprinting (`src/04_fingerprint.py`)

- Summarizes each of the `32` detected consensus events against clean training `HH:MM` time-of-day baselines across 7 signals (`dc_power`, `ac_power`, `performance_ratio`, `irradiance`, `module_temp`, `ac_dc_ratio`, `irr_power_consistency`), recording mean/min/max, abs/`%` deviation, deadband-guarded direction, 2-SD chronological onset order (`first_simultaneous = 31` events), residual slope (`-57.22` to `+43.65 %/hr`), event shape (`STEP`: 12, `TRANSIENT`: 9, `UNCLEAR`: 7, `GRADUAL`: 4), and time-of-day (`MIDDAY`: 26, `MORNING`: 4, `AFTERNOON`: 2). Preserves missing `ac_dc_ratio` on `EVT_0030` (`dc_power == 0`) as `NA`.

## 14. Knowledge Graph Design (`src/05_rootcause.py`)

- Directed NetworkX graph (`results/knowledge_graph.graphml`) with **`13` nodes** (`7` fault causes, `5` physical signals `Irradiance`, `Module_Temp`, `DC_Power`, `AC_Power`, `Performance_Ratio`, plus component node `Inverter`) and **`33` edges** (`24` cause-to-signal `cause_effect` + `9` `physical_dependency` edges).
- Each candidate cause computes a normalized weighted signature score `sum(w_i * sat_i) / sum(w_i)` across applicable rules in `[0, 1]`, preserving full rule-level JSON traces in `ranked_causes.csv` (`224` rows = `32 x 7`).

## 15. Granger Causality (`src/05_rootcause.py`)

- Tests whether `module_temp`, `irradiance`, or `ac_dc_ratio` Granger-predicts event `residual_pct` over `[start_time - 1h, end_time]` (`maxlag <= 4`, `p < 0.05`) using `statsmodels.tsa.stattools.grangercausalitytests`.
- Enforces sample sufficiency (`n >= 8` for `lag >= 1`) and constant-series guards: valid availability is `18/32` (`module_temp`, `5` significant), `18/32` (`irradiance`, `4` significant), `11/32` (`ac_dc_ratio`, `1` significant).
- Predictor weights map strictly to physically relevant causes. When all mapped Granger tests for a cause are unavailable, `granger_evidence` remains `NA` (`105/224` rows) and `final_score` renormalizes to `1.0 * signature_score` (`0.7 * Signature + 0.3 * Granger` when available).

## 16. Counterfactual Analysis (`src/06_confidence.py`)

Restores only the suspected cause-specific signal to its clean training baseline:
- **Independent Non-Circular (`n = 18`):** `Grid_Curtailment` (`n = 8`, `EF = 0.75–1.00`) and `Inverter_Fault` (`n = 10`: `2` AC/DC losses `EF = 0.66–0.99`; `8` DC+AC trips `EF = 0.0000–0.0004`) restore `ac_dc_ratio` to clean median `0.978496` while keeping measured `dc_power` untouched.
- **Circular Consistency Only (`n = 9`):** `Partial_Shading` (`7`), `String_Module_Degradation` (`1`), and positive-loss `Sensor_Fault` (`1`) force `P_cf == P_expected` (`EF = 1.0` by algebraic identity); explicitly flagged as consistency checks rather than causal proof.
- **Unavailable (`n = 5`):** `EVT_0009`–`EVT_0011`, `EVT_0032` (non-positive loss denominator) and `EVT_0030` (`dc_power == 0` throughout) stay `NA`.

## 17. Confidence Methodology (`src/06_confidence.py`, `results/phase2_scientific_audit.txt`)

- Combines three `[0, 1]` components: `Confidence_orig = 0.4 * Stability + 0.3 * Explained_fraction + 0.3 * Normalized_margin` (where Stability runs `20` deterministic `+/-10%` threshold & `+/-15m` shift perturbations per event, `640` rows; Margin = `(top1 - top2) / max(|top1|, eps)`; plus conformal check against clean training `Q90 = 14.4063%`).
- Decisions: `HIGH` (`conf >= 0.6` and valid `EF >= 0.3` -> `14/32`), `MEDIUM` (`0.4 <= conf < 0.6` -> `2/32`), `UNKNOWN / NEEDS INVESTIGATION` (`conf < 0.4` or `EF < 0.3` or `NA` -> `16/32`).
- **Circular-Aware Alternative (`10_calibration.py`):** Excludes circular `EF = 1.0` via `Confidence_alt = (0.4/0.7) * Stability + (0.3/0.7) * Margin`, shifting decisions to `HIGH = 10`, `MEDIUM = 5`, `UNKNOWN = 17`. Both are heuristic composite scores, **not** posterior probabilities.

## 18. Evaluation Methodology (`src/08_evaluate.py`)

- **Strict 1-to-1 Matching:** Matches each consensus event to at most one injection window with `>= 50.0%` inclusive temporal overlap (descending overlap fraction, overlap minutes, IDs).
- **Baseline Separation:** Partitions the `32` consensus events into `13` `ORIGINAL_BASELINE_ONLY`, `1` `HYBRID_BASELINE_AND_INJECTED` (`EVT_0022` merges `EVT_0053` + `INJ_0057`), `18` `NEWLY_DETECTED_INJECTED_OVERLAP`, and `0` `UNMATCHED_NEW_EVENT` (`0.000/day` proxy). Never counts baseline anomalies as confirmed false alarms.

## 19. Ablation Study (`src/09_ablation.py`)

- **Detection Ablation:** Compares `physics_only` (`8/70`), `iforest_only` (`7/70`), `autoencoder_only` (`9/70`, `48` unmatched `3.429/day`), `full_consensus_2of4` (`11/70 = 15.7%`, `0` unmatched `0.000/day`), and supplementary `group_only_supplementary` (`5/70`). Demonstrates Physics (`partial_shading` `8/10`) complements ML detectors (`grid_curtailment` `6/10`).
- **Attribution Ablation (`n = 11` matched):** `signature_only` (`90.9%` Top-1 / `90.9%` Top-2) and `signature_plus_granger` (`81.8%` / `90.9%`) strongly outperform the `1,000`-trial `random_baseline` (`seed = 42`: `14.3% +/- 10.2%` Top-1, `29.0% +/- 13.4%` Top-2). Adding Granger differed only on tied `EVT_0024` (safely caught as `UNKNOWN`).

## 20. Calibration Analysis (`src/10_calibration.py`)

- Evaluates only the `11` valid matched events across 5 equal-width `0.20` bins and 3 decision-band bins (`21` unmatched/baseline events strictly excluded):
  - **Original:** `mean_conf = 0.6788`, `obs_top1_acc = 0.8182` (`9/11`), `ECE = 0.1940`, `Brier = 0.0931`.
  - **Alternative Circular-Aware:** `mean_conf = 0.5982`, `obs_top1_acc = 0.8182` (`9/11`), `ECE = 0.2201`, `Brier = 0.1327`.
- Small sample warning (`n = 11`, empty `[0.0, 0.2)` bin for Original) means calibration statistics are descriptive only.

## 21. Dashboard Instructions (`app.py`)

Launch the read-only 7-page dashboard (white background `#FFFFFF`, dark text `#111111`, red accent `#C62828` configured in `.streamlit/config.toml`) using cached CSV/JSON loaders without retraining models:
- **Page 1 – Executive Overview:** 7 KPI cards (observations, `32` events, `70` injections, `15.7%` coverage, `81.8%` Top-1, `90.9%` Top-2, status distribution), coverage warning, plant AC/environment plot, 5-detector table, latest diagnosis card (`EVT_0032`).
- **Page 2 – Data Exploration:** Interactive Date/Split/Daytime filters over `AC Power`, `DC Power (scaled)`, `Irradiance`, `Module Temp`, quality KPIs, and raw vs processed tables.
- **Page 3 – Anomaly Detection:** Detector switcher (`consensus`, `physics`, `group`, `iforest`, `autoencoder`) reconstructing per-detector events/durations & overlaying shaded anomaly intervals on score traces.
- **Page 4 & Page 5:** Driven by sidebar **Event Inspection Selector** (`EVT_0001`–`EVT_0032`) showing 7-signal fingerprints, ranked causes, Granger/rule evidence, recommendations, Orig vs Alt confidence, 20 stability runs, and independent vs circular vs NA counterfactual audits.
- **Page 6 – Evaluation & Ablation:** Detection metrics + delay KPIs, attribution table (explicit `NA` for 5 zero-match categories), ablations, calibration bins, ECE & Brier cards.
- **Page 7 – Scientific Visualizations:** All four `300` DPI figures with captions, limitations, and `figure_descriptions.txt`.

## 22. Installation Instructions

```powershell
cd pv_rca
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Direct dependencies (`requirements.txt`): `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `networkx`, `matplotlib`, `streamlit`, `python-docx`, `python-pptx`, `pytest`.

## 23. Complete Pipeline Execution (`run_all.py`) & Automated Tests (`tests/`)

```powershell
# Inspect CLI flags and verified 12-stage order
python run_all.py --help
python run_all.py --list-stages

# Execute full 12-stage pipeline (never auto-launches Streamlit)
python run_all.py --run-all

# Clean-run integration verification in an isolated temp directory (24/24 deterministic parity)
python run_all.py --clean-test

# Run automated pytest validation suite (17 tests across all phases & dashboard)
pytest tests -v

# Launch interactive dashboard
streamlit run app.py
```

## 24. Results Summary & Project Structure

| Metric | Observed Value | Denominator / Notes |
| :--- | :---: | :--- |
| Consensus Event Coverage (`>= 50%` 1-to-1) | **15.7%** (`11 / 70`) | `partial_shading=5/10`, `grid_curtailment=6/10`; 5 others `0/10` |
| Unmatched New Events / Clean Test Day | **0.000 / day** (`0 / 32`) | Excludes `13` baseline-only + `1` hybrid event |
| Attribution Accuracy (Signature+Granger) | **81.8%** Top-1 (`9/11`), **90.9%** Top-2 (`10/11`) | `signature_only=90.9%`, `random_baseline=14.3%+/-10.2%` |
| Decision Status Distribution (`32` events) | **Orig:** `14` HIGH, `2` MED, `16` UNK | **Alt:** `10` HIGH, `5` MED, `17` UNK |
| Clean-Run Determinism (`run_all.py --clean-test`) | **24 / 24 exact matches** (`493.40s` isolated) | `23` byte SHA-256 identical + path-normalized `diagnoses.json` |
| Automated Validation Suite (`pytest tests -v`) | **17 / 17 PASS** (`108.99s`) | Covers data, detection, RCA, confidence, eval, UI, pipeline |

**Directory Structure & Key Files:**

```text
pv_rca/
├── app.py                              # 7-page read-only Streamlit dashboard
├── run_all.py                          # 12-stage CLI orchestrator (--run-all, --clean-test)
├── requirements.txt                    # Python dependencies
├── README.md                           # Comprehensive project documentation
├── .streamlit/config.toml              # White / dark / red (#C62828) theme
├── data/
│   ├── raw/                            # Immutable Plant_1/Plant_2 Kaggle CSVs
│   ├── clean/                          # plant1_merged.csv, plant1_aggregated.csv, features.csv, detector_flags.csv, events.csv
│   └── injected/                       # injected_test_data.csv, test_set_labels.csv, injected_detector_flags.csv, injected_events.csv
├── src/                                # 01_preprocess.py .. 11_visualize.py + detect_injected.py
├── tests/                              # pytest suite (7 modules, 17 tests)
├── results/
│   ├── figures/                        # fig1..fig4 (300 DPI PNGs)
│   ├── *.csv / *.json / *.graphml      # Fingerprints, KG, rankings, diagnoses, eval, ablation, calibration
│   └── *_summary.txt / *_validation.txt / *_audit.txt
└── report/
    ├── PV_RCA_Final_Project_Report.docx
    ├── PV_RCA_Final_Presentation.pptx
    └── preprocessing/feature/detection/injection summaries
```

## 25. Scientific Limitations

1. **Low Consensus Event Coverage (`15.7%`):** Five fault categories (`soiling`, `inverter_fault`, `string_degradation`, `sensor_fault`, `environmental_transient`) yield `0/10` matched consensus detections at `>= 50%` overlap and are unvalidated (`NA`).
2. **Synthetic Fault Evaluation:** Quantitative metrics reflect controlled perturbations on Plant 1 test data rather than real-world multi-site field failure prevalence.
3. **Small Calibration Population (`n = 11`):** ECE and Brier scores on `11` events cannot establish statistical probability calibration.
4. **Heuristic Confidence Scores:** Composite scores on `[0, 1]` measure internal consistency rather than posterior class probabilities.
5. **Circular Counterfactuals (`9/32` Events):** Algebraic `explained_fraction = 1.0` does not constitute independent causal validation.
6. **Unverified Power Units:** Raw headers do not distinguish W vs kW (`units_verified = False`).

## 26. Future Enhancements

- Adaptive per-fault sensitivity tiers (cumulative CUSUM/EWMA trend branch alongside Consensus) to improve recall on slow `soiling` and `string_degradation` drifts without losing zero-unmatched precision.
- Independent physical irradiance reconstruction from peer-inverter arrays or satellite irradiance feeds to break the circularity in `Sensor_Fault` and `Partial_Shading` counterfactuals.
- Extension & cross-plant generalization validation on `Plant_2_Generation_Data.csv` / `Plant_2_Weather_Sensor_Data.csv` already staged in `data/raw/`.
- Post-hoc Platt/isotonic calibration once larger labelled field cohorts (`n >= 100` events per category) become available.
