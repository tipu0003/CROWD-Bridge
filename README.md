# CROWD-Bridge

Condition at the next observed inspection and new-poor screening. The linked source is the US National Bridge Inventory as harmonised in [BridgeSpan 1.1.0](https://doi.org/10.5281/zenodo.24915907) by M. T. I. Talukder and M. H. Sajib (CC BY 4.0). The analysis selects fields and years, matches adjacent submissions and derives outcomes. It uses only 2019–2025.

## Reproduction

Run in a fresh directory with Python 3.12.10 and a compatible PyTorch installation. The measured environment used Windows 11, 64 GB RAM, 28 logical processors, an RTX A1000, torch 2.11.0+cu128, numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0, requests 2.34.2 and Matplotlib. Use a CUDA build for acceleration. CPU execution is also supported. Allow space for intermediate tables. Commands run sequentially to bound memory.

```
python -m pip install -r requirements.txt
python prepare.py
python fit.py 2023 2024 2025 2025out
python selection.py
python evaluate.py
python sensitivity.py
python precision.py
python component_checks.py
python interval_sensitivity.py
python verify.py
python figures.py
python tables.py
```

The download is about 313 MB. If Zenodo is unavailable, place the versioned bridgespan_panel_2016_2026_csv.zip in this directory before running prepare.py. The script checks its digest. Only read pickle files created locally by these commands. GPU operations, threading and library versions may affect fitted values. The measured concurrent run took 133, 209 and 224 seconds for the respective temporal fits and 22 seconds for the separate spatial fit, excluding preparation, screening ablation and reporting. Seeds are 71 for training, 73 for feature subsampling and propensity folds, 711 for tie order and 742 for cluster resampling.

## Inputs and outcomes

The parallel lists fields and names in prepare.py map source columns to internal names. D, S, B and C correspond to NBI items 58, 59, 60 and 62. Only numeric ratings 0–9 enter the minimum. N has a separate indicator. The state and trimmed submitted identifier must be unique in each file. The annual manifest counts rows before and after key exclusions. Invalid inspection dates precede reversed and same-month exclusions. Positive month gaps require ratings at both ends. A new-poor event requires an origin minimum of at least 5 and endpoint minimum of at most 4. Future gaps and outcomes never enter the input design.

## Outputs

The root contains aggregate data so the final two commands also work without training. Table fragments use the manuscript class. Figures use vector PDF. The files framework, bridge, culvert and folds are conceptual. The remaining ten show measured data. results.json contains the direct inputs for tables, many figures and the year-specific estimates. The precision plot reads pr.csv, retaining every recall increment. Event AP integrates precision over recall increments. Flow and months give annual accounting and all elapsed months. Selection and missing give jurisdiction-specific summaries. The year-named text files give encoded column order. Year-specific selection CSVs give feature counts across 30 draws. Coverage gives the denominators, widths and coverage for each jurisdiction. Strata reports within-list yields by current rating and state at each national budget. Blank entries indicate undefined quantities, including unbounded inverse precision. Tests gives the 16 paired tests. Sensitivity lists excluded pairs, excluded events, MAE and event AP after removing intervals above 60 months. Verify checks Holm adjustment independently, checks persistence and event identities, and reports random tie ranges and geographic counts.

For results.json the model order within each array is N, poor cases, MAE, ROC AUC, all-poor AP, Brier, event AP and events. Budget rows use the metric order in strata.csv up to NNIHigh, followed by replacement count. Stateful group weighting and empirical risk minimisation use the same ordinal architecture. Physical denotes the reduced design. Forecasts are conditional on observable follow-up. No result measures causal safety or realised financial benefit.

## Component and interval checks

The component audit distinguishes a poor score at follow-up from a change measured on the same component. For 2025, eight new-poor structures had no baseline score for any component rated poor at follow-up. One appeared on the 5,000-place list. Annual rates include Wilson limits for incidence, precision and recall. State history gives event AP in three jurisdictions when their historical records are available. The missingness report counts blank categorical strings as missing. All 24 blank material codes occurred in date-ineligible pairs.

The interval sensitivity file compares two exploratory ways of filling the last fifth of each list. The first sorts by interval width and then risk. The second sorts by threshold crossing and then risk. The primary reserve comparison in the fixed 16-test family sorts by crossing, upper endpoint and risk. Table 7 distinguishes width from the primary reserve rule. These alternatives are descriptive. The precision curves retain the full-inclusion point and every recall increment. Figure 10 omits the artificial precision of one for an empty list.
