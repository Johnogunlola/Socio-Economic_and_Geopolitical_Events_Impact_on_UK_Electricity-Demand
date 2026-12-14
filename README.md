# Socio-Economic_and_Geopolitical_Events_Impact_on_UK_Electricity-Demand# Evaluating Socio-Economic and Geopolitical Events Impact on UK Electricity Demand using Explainable AI

### Event-aware, time-validated demand modelling with LightGBM, XGBoost and Random Forest, explained with SHAP

![Topic](https://img.shields.io/badge/topic-UK%20electricity%20demand-orange)
![Models](https://img.shields.io/badge/models-LightGBM%20%7C%20XGBoost%20%7C%20Random%20Forest-blue)
![Explainability](https://img.shields.io/badge/explainability-SHAP-purple)
![Period](https://img.shields.io/badge/data-2009--2024%20hourly-lightgrey)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22892145-00629B)](https://doi.org/10.5281/zenodo.22892145)
[![IJERT](https://img.shields.io/badge/IJERT-Vol.%2014%20Issue%2006-00629B)](https://www.ijert.org/evaluating-socio-economic-and-geopolitical-events-impact-on-uk-electricity-demand-using-explainable-ai-ijertconv14is060046)
![Paper licence](https://img.shields.io/badge/paper-open%20access%20CC%20BY%204.0-brightgreen)


> How much did Brexit, COVID-19 lockdowns, the war in Ukraine and the 2022–23 energy price crisis change UK electricity demand, and can an explainable model show it? This project merges 16 years of hourly demand with climate, economic, pandemic, calendar, renewable-generation and geopolitical-event data, then compares Random Forest, XGBoost and LightGBM under time-aware validation. **LightGBM is best on the 2022–2024 holdout (RMSE 1,590 MW, R² 0.920)**, and SHAP shows that temporal, weather and event-based features drive demand.

**Published paper:** [Evaluating Socio-Economic and Geopolitical Events Impact on UK Electricity Demand using Explainable AI](https://www.ijert.org/evaluating-socio-economic-and-geopolitical-events-impact-on-uk-electricity-demand-using-explainable-ai-ijertconv14is060046) (open access, [PDF](https://www.ijert.org/research/IJERTCONV14IS060046.pdf))

DOI: [10.5281/zenodo.22892145](https://doi.org/10.5281/zenodo.22892145) · *International Journal of Engineering Research & Technology (IJERT)*, Vol. 14, Issue 06, ACSCON – 2026 conference issue, published 15 June 2026 · Paper ID IJERTCONV14IS060046 · ISSN 2278-0181

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [Conclusion](#conclusion)
- [Scope, Limitations and Reproducibility Notes](#scope-limitations-and-reproducibility-notes)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [References](#references)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** Electricity demand is shaped by weather, the economy, the calendar and, increasingly, by shocks. UK demand fell steadily after 2009 as efficiency improved and heavy industry declined. The COVID-19 lockdowns, the 2022 invasion of Ukraine and the energy price crisis then produced further anomalies. Conventional forecasting models rarely quantify what such events do to demand, and black-box models do not say why a prediction moved.

**What this project does.**

- Builds a **multi-source, event-aware dataset** of hourly UK electricity demand from 2009 to 2024, linked to climate, economic, COVID-19, holiday, renewable-generation and geopolitical indicators.
- Runs an **exploratory analysis** of daily, weekly, seasonal and long-run patterns, and of the effect of the COVID-19 and Ukraine-war periods, temperature, renewables, GDP, population and calendar effects (the notebook in this repository).
- Benchmarks **Random Forest, XGBoost and LightGBM** with forward-chaining time-series validation and a 2022–2024 holdout.
- Uses **SHAP** (global and local attributions) and **counterfactual perturbation** to rank drivers and judge the direction of their effect.
- Frames the results for **grid operators and policymakers** planning for shocks and the energy transition.

**Who it is for.** Energy analysts, grid planners and researchers who need an interpretable, shock-aware demand baseline, and students looking for a worked example of event-aware time-series modelling.

**Tech stack.** Python, pandas, NumPy, SciPy, statsmodels, Matplotlib, Seaborn for the analysis; LightGBM, XGBoost, scikit-learn and SHAP for the modelling described in the paper.

![UK electricity demand 2009–2024](images/EDA_Fig1_TimeSeries_Overview.png)
*Hourly demand (top) and monthly average demand (bottom), 2009–2024, with the Brexit referendum, the first COVID-19 lockdown and the start of the Ukraine war marked.*

---

## Objectives

1. **Rank** the external events (and other drivers) that shape UK electricity consumption.
2. **Predict** consumption under varying external conditions with accurate, explainable models.
3. **Gauge the size and direction** of each event category's effect, using feature attribution and counterfactual analysis.
4. **Offer practical guidance** to policymakers and energy operators on resilience planning.

---

## Data Sources

| Group | Source | Notes |
|---|---|---|
| **Demand and renewable generation** | Kaggle, [UK Electricity Consumption Dataset (2009–2024)](https://www.kaggle.com/datasets/jvidalrod/uk-electricity-consumption-2009-2024), J. Vidal Rodriguez (2022) | Target is demand in MW; embedded wind and solar generation are also in the merged file |
| **Climate** | [Copernicus ERA5 reanalysis](https://cds.climate.copernicus.eu/) (C3S / ECMWF) | Temperature (stored in kelvin), dew point, total precipitation |
| **Economy and population** | [UK Office for National Statistics](https://www.ons.gov.uk/) | GDP (total GVA, production, manufacturing, electricity and gas) and population |
| **COVID-19 policy and health** | [Oxford COVID-19 Government Response Tracker](https://www.bsg.ox.ac.uk/covidtracker) (Hale et al.) | New cases and deaths, stringency index and policy indicators |
| **Calendar and holidays** | Global Holiday Dataset, as cited in the paper ([WorldPop](https://www.worldpop.org/), University of Southampton) | Weekend, public-holiday, school-holiday and workday flags |
| **Geopolitical events** | Coded manually by the authors | Brexit milestones, the Ukraine war and the energy price crisis |

The notebook in this repository starts from the merged file `Master_Dataset_Hourly_2009_2024_With_Lags.csv`: **135,536 hourly rows × 57 columns**, 2009-01-08 to 2024-12-05, with no missing values after preparation. Check each provider's terms before redistributing any raw or merged data.

**Columns of the merged dataset**

| Group | Columns |
|---|---|
| **Target** | `electricity_demand` (MW) |
| **Renewables** | `embedded_wind_generation`, `embedded_solar_generation` |
| **Climate** | `temperature_2m`, `dewpoint_2m`, `total_precipitation` |
| **Economy and population** | `GDP_Total_GVA`, `GDP_Production`, `GDP_Manufacturing`, `GDP_Electricity_Gas`, `population` |
| **Calendar** | `weekend`, `holiday`, `school`, `workday` |
| **COVID-19** | `new_cases`, `new_deaths`, `stringency_index_avg`, `c2m_workplace_closing`, `c1m_school_closing`, `c6m_stay_at_home_requirements`, `economic_support_index` |
| **Events** (integer flags) | `brexit_event`, `covid_lockdown`, `ukraine_war`, `energy_price_crisis`, `any_major_event` |
| **Time** | `hour`, `day_of_week`, `day_of_month`, `month`, `quarter`, `year`, `week_of_year`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `is_business_hour`, `is_morning_peak`, `is_evening_peak` |
| **Lag, rolling and difference** (16) | `demand_lag_{1,2,3,24,48,168}h`, `demand_rolling_{mean,std,min,max}_24h`, `demand_rolling_{mean,std}_168h`, `demand_diff_{1,24,168}h`, `demand_pct_change_24h` |

---

## Methodology

### 1. Data integration and preparation

Heterogeneous sources are cleaned (missing values and inconsistencies removed), time-synchronised and normalised into one hourly table. The paper does not describe the merge keys or how monthly and annual series (GDP, population) are aligned to the hourly index; the merge code is not part of the notebook in this repository.

### 2. Event indicators

| Event | Date used in the analysis |
|---|---|
| Brexit referendum | 23 June 2016 |
| First COVID-19 lockdown | 23 March 2020 (lockdown window to 19 July 2021 in the notebook) |
| Ukraine war | 24 February 2022 |
| Energy price crisis | February 2022 – December 2023 in the paper's before/after comparison (shaded as September 2021 – June 2023 in the notebook's plot) |

### 3. Features

Predictors fall into temporal, weather, economic, renewable-generation, COVID-19, holiday and event groups (see the column table above). The paper states that **lag features were deliberately excluded** from the models because they would not be available operationally. The merged file still contains 16 lag, rolling and difference columns, which the notebook uses for exploratory correlation analysis only.

### 4. Validation protocol

| Partition | Period | Use |
|---|---|---|
| **Training** | 2009 – 2021 (about 80% of the data) | model fitting |
| **Cross-validation** | within the training period | forward-chaining (expanding-window): fold *k* trains on observations 1…*t_k* and validates on the next *h* observations |
| **Test** | 2022 – 2024 | held out for final evaluation; covers the Ukraine war and the energy crisis |

### 5. Models

**Random Forest**, **XGBoost** and **LightGBM** are compared. The paper does not report hyperparameters or the tuning procedure, and does not state the value of the validation horizon *h*.

### 6. Explainability

- **SHAP:** additive attributions ŷ(x) = φ₀ + Σ φⱼ(x); global importance is the mean absolute attribution across samples, and local explanations are examined for disruption periods.
- **Counterfactual analysis:** selected drivers are perturbed and predictions re-estimated, Δŷ = ŷ(x′) − ŷ(x), to judge the direction and size of each driver's effect.
- Tree-based feature importances are reported alongside SHAP.

### 7. Exploratory analysis in the notebook

The notebook `Electricity_demand_Analysis.ipynb` produces the descriptive evidence behind the paper. Each section saves a 300-dpi figure.

| Section | Analysis | Output file |
|---|---|---|
| 3.1 | Full series and monthly average, with event markers | `EDA_Fig1_TimeSeries_Overview.png` |
| 3.2 | Additive seasonal decomposition (daily means, period 365) | `EDA_Fig2_Seasonal_Decomposition.png` |
| 3.3 | Hour-of-day and day-of-week profiles | `EDA_Fig3_Hourly_Weekly_Patterns.png` |
| 3.4 | Monthly profile and yearly distributions | `EDA_Fig4_Monthly_Yearly_Patterns.png` |
| 4.1 | Pre-COVID, lockdown and post-lockdown comparison | `EDA_Fig5_COVID19_Impact.png` |
| 4.2 | Pre-war versus war and energy-crisis demand | `EDA_Fig6_Ukraine_Energy_Crisis.png` |
| 5.1 | Temperature versus demand (cubic fit and 10 temperature bins) | `EDA_Fig7_Temperature_Demand.png` |
| 5.2 | Embedded wind and solar generation trends | `EDA_Fig8_Renewable_Generation.png` |
| 6.1 | GDP sectors versus demand (monthly) | `EDA_Fig9_GDP_Impact.png` |
| 6.2 | Population and demand per capita | `EDA_Fig10_Population_Impact.png` |
| 6.3 | Workday, weekend, public-holiday and school-holiday effects | `EDA_Fig11_Calendar_Effects.png` |
| 8 | Correlation matrix of key variables | `EDA_Fig9_Correlation_Matrix.png` |
| 9 | Correlation of lag, rolling and difference features with demand | `EDA_Fig10_Lag_Correlations.png` |
| 10 | Printed summary report | console output |

---

## Evaluation Metrics

| Metric | Use |
|---|---|
| **RMSE** (MW) | Primary error measure; penalises large misses, which matter for grid planning |
| **MAE** (MW) | Typical absolute error |
| **MAPE** (%) | Scale-free error |
| **R²** | Share of demand variance explained |
| **Training time** | Practical cost of each model (hardware not stated in the paper) |

---

## Results

### Model comparison (2022–2024 holdout test set)

| Model | RMSE (MW) | MAE (MW) | R² | MAPE (%) | Training time |
|---|---|---|---|---|---|
| Random Forest | 1,745 | 1,331 | 0.904 | 5.75 | 563 s |
| XGBoost | 1,727 | 1,372 | 0.906 | 5.92 | **6 s** |
| **LightGBM** | **1,590** | **1,243** | **0.920** | **5.33** | 22 s |

LightGBM has the lowest error on every accuracy metric, and its RMSE is **137 MW lower than XGBoost's**. XGBoost trains fastest and Random Forest slowest.

### Explainability (SHAP)

Temporal variables are the most important predictors, climate variables add further explanatory power, and economic and event-based features capture longer-term shifts and shock-related deviations. The SHAP summary plot (feature-level ranking) is in the paper.

### Exploratory findings

| Finding | Value | Source |
|---|---|---|
| Observations | 135,536 hourly rows, 2009-01-08 to 2024-12-05 | Notebook output |
| Mean / median demand | 28,368 MW / 27,712 MW | Notebook output |
| Standard deviation / coefficient of variation | 7,093 MW / 25.00% | Notebook output |
| Minimum / maximum demand | 8,600 MW / 53,149 MW | Notebook output |
| Evening peak | 18:00, 34,395 MW | Notebook output and paper |
| Morning peak | 09:00, 31,344 MW | Paper |
| Overnight low | 04:00, 20,722 MW | Notebook output |
| Daily swing (peak hour minus low hour) | 13,673 MW (48.2% of mean) | Notebook output |
| Weekday vs weekend average | 29,413 MW vs 25,748 MW (**−12.5%** at weekends) | Notebook output and paper |
| Seasonal swing | about ±4,000 MW around trend; December highest, August lowest | Paper |
| Pre-COVID vs lockdown average | 27,205 MW → 24,658 MW (−2,546 MW, **−9.36%**) | Notebook output |
| Pre-war vs war and energy crisis | 26,408 MW → 23,667 MW (**−10.4%**) | Paper |
| Embedded wind (annual mean) | 641.1 MW (2009) → 1,828.0 MW (2024), +185.1% | Notebook output |
| Embedded solar (annual mean) | 0 MW (2009) → 1,637.0 MW (2024) | Notebook output |
| Strongest correlations with demand | population −0.434, hour 0.424, dew point −0.396, manufacturing GDP −0.378, total GVA −0.368 | Notebook output |
| Strongest lag correlations | 1 h: 0.9655 · 168 h: 0.9494 · 24 h: 0.9302 | Notebook output |

The COVID and Ukraine figures are **raw before/after averages**; see the notes below on how to read them.

<img width="1587" height="1187" alt="image" src="https://github.com/user-attachments/assets/0ac772bf-f6ad-4368-a789-765bb7d9620f" />


*Average demand by hour of day (morning and evening peaks) and by day of week (weekday versus weekend).*

<img width="1088" height="1608" alt="Energy vs Temp" src="https://github.com/user-attachments/assets/0aea40d4-8e91-411e-8a8b-7b927b8d4262" />

*Demand against temperature, with a cubic fit and demand averaged over 10 temperature bins. The paper describes the relationship as U-shaped.*

<img width="1587" height="986" alt="image" src="https://github.com/user-attachments/assets/ca19fcab-cc0d-46d2-b36c-02a611e4779b" />

*Demand through 2019–2022 with the lockdown period shaded, and demand distributions before, during and after lockdown.*

<img width="650" height="240" alt="Ukraine War" src="https://github.com/user-attachments/assets/860be168-040d-4c0b-a303-0ed8970477fd" />

*Monthly average demand from 2021 to mid-2024, with the start of the war and the energy-price-crisis window marked.*

<img width="1290" height="1152" alt="image" src="https://github.com/user-attachments/assets/4a0b2384-a9cb-4d92-b668-8499c951121f" />

*Correlation matrix of the key variables (lag features excluded for clarity).*

---

## Key Insights

1. **LightGBM is the best model here.** It leads on RMSE, MAE, MAPE and R², and trains about 26 times faster than Random Forest on the same data (22 s against 563 s).
2. **Time and weather come first.** SHAP ranks temporal variables highest, then climate, then economic and event-based features, so calendar and weather explain most of the variation and events add shock-related deviations on top.
3. **Demand has a strong daily rhythm.** It rises to a morning peak at 09:00, a larger evening peak at 18:00, and falls to an overnight low at 04:00, a swing of nearly half the mean.
4. **Weekends are quieter.** Average weekend demand is 12.5% below weekday demand.
5. **Temperature has a U-shaped relationship with demand.** Winter months dominate the monthly profile, with December the highest month and August the lowest, and the paper attributes the higher winter demand mainly to heating.
6. **Shocks coincide with lower demand.** Average demand was lower during the lockdown period and again during the war and energy-price crisis, which the authors link to price-driven conservation and industrial cutbacks. These are descriptive comparisons, not causal estimates.
7. **Demand per person is falling.** Population rises while per-capita demand declines, which helps explain why population and GDP correlate *negatively* with demand over the sample.
8. **Renewables are growing.** Embedded wind output nearly tripled between 2009 and 2024, and embedded solar went from nothing to about 1.6 GW on average.

---

## Conclusion

The study offers an **event-sensitive forecasting framework** that combines heterogeneous national datasets, shows that **explainable machine learning can represent both the size and the direction of demand drivers**, and supports policymakers and grid operators planning for shocks and the long-term transition. LightGBM gives the most accurate forecasts on the 2022–2024 holdout, and SHAP keeps them interpretable.

**Limitations (stated in the paper).** The data are secondary sources with inconsistent temporal granularity, measurement standards and documentation, despite preprocessing; geopolitical events are coded manually, which is subjective; the models omit electricity prices, grid constraints, fuel costs and real-time behavioural indicators.

**Future work.** Add prices, grid constraints, fuel costs and real-time behavioural indicators to sharpen forecasts and the attribution of event effects.

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/<your-username>/<Socio-Economic and Geopolitical Events Impact on UK Electricity Demand using Explainable AI
>.git
cd <Socio-Economic and Geopolitical Events Impact on UK Electricity Demand using Explainable AI
>

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

`requirements.txt` (analysis notebook):

```text
pandas
numpy
scipy
statsmodels
matplotlib
seaborn
jupyter
# for the modelling described in the paper:
scikit-learn
lightgbm
xgboost
shap
```

**Data.** Build or obtain the merged hourly file `Master_Dataset_Hourly_2009_2024_With_Lags.csv` from the sources listed in [Data Sources](#data-sources) and place it in `data/`. The notebook has a Google Drive mount in its second cell and reads the CSV from a Drive path. For a local run, delete the mount cell and point the `pd.read_csv(...)` call at `data/Master_Dataset_Hourly_2009_2024_With_Lags.csv`.

**Run.**

```bash
jupyter notebook notebooks/Electricity_demand_Analysis.ipynb
```

## Repository Structure

```text
├── notebooks/
│   └── Electricity_demand_Analysis.ipynb   # exploratory analysis: patterns, events, climate, economy, correlations
├── data/                                   # merged hourly CSV (not committed if source terms restrict it)
├── images/                                 # EDA_Fig*.png produced by the notebook, used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## References

**Data**

- J. Vidal Rodriguez, [UK Electricity Consumption Dataset (2009–2024)](https://www.kaggle.com/datasets/jvidalrod/uk-electricity-consumption-2009-2024), Kaggle, 2022.
- H. Hersbach *et al.*, "The ERA5 global reanalysis," *Quarterly Journal of the Royal Meteorological Society*, 146(730), 2020. [doi:10.1002/qj.3803](https://doi.org/10.1002/qj.3803)
- T. Hale *et al.*, "A global panel database of pandemic policies (Oxford COVID-19 Government Response Tracker)," *Nature Human Behaviour*, 5, 2021. [doi:10.1038/s41562-021-01079-8](https://doi.org/10.1038/s41562-021-01079-8)
- UK Office for National Statistics, [GDP and population statistics](https://www.ons.gov.uk/).

**Methods**

- L. Breiman, "Random Forests," *Machine Learning*, 45, 2001. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
- T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *KDD*, 2016. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
- G. Ke *et al.*, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," *NeurIPS*, 2017.
- S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)

The paper's own reference list (21 entries) is on the [IJERT page](https://www.ijert.org/evaluating-socio-economic-and-geopolitical-events-impact-on-uk-electricity-demand-using-explainable-ai-ijertconv14is060046).

---

## Citation

If you use this work, please cite the paper:

```
O. C. Adewole, O. A. Ojo, J. O. Ogunlola, O. V. Omolade, M. O. Oparinde, and
B. K. Oyebamiji, "Evaluating Socio-Economic and Geopolitical Events Impact on UK
Electricity Demand using Explainable AI," Int. J. Eng. Res. Technol. (IJERT),
vol. 14, no. 6, ACSCON – 2026, Jun. 2026, doi: 10.5281/zenodo.22892145.
[Online]. Available: https://www.ijert.org/evaluating-socio-economic-and-geopolitical-events-impact-on-uk-electricity-demand-using-explainable-ai-ijertconv14is060046
```

```bibtex
@article{adewole_uk_electricity_demand_events_xai,
  author    = {Adewole, Oluwakemisola Christiana and Ojo, Olayinka Anthony and Ogunlola, John Olalere and Omolade, Opeyemi Victor and Oparinde, Mariam Omolola and Oyebamiji, Bisola Kafayat},
  title     = {{Evaluating Socio-Economic and Geopolitical Events Impact on UK Electricity Demand using Explainable AI}},
  journal   = {International Journal of Engineering Research \& Technology (IJERT)},
  volume    = {14},
  number    = {6},
  year      = {2026},
  month     = jun,
  issn      = {2278-0181},
  doi       = {10.5281/zenodo.22892145},
  url       = {https://www.ijert.org/evaluating-socio-economic-and-geopolitical-events-impact-on-uk-electricity-demand-using-explainable-ai-ijertconv14is060046},
  note      = {ACSCON -- 2026 conference issue}
}
```

---

## Authors

| Author | Affiliation | ORCID |
|---|---|---|
| Oluwakemisola Christiana Adewole | Research and Doctoral College, University of Greater Manchester, UK | [0009-0005-2027-9496](https://orcid.org/0009-0005-2027-9496) |
| Olayinka Anthony Ojo | Computing Department, University of Greater Manchester, UK | [0000-0003-3209-549X](https://orcid.org/0000-0003-3209-549X) |
| John Olalere Ogunlola | Research and Doctoral College, University of Greater Manchester, UK | [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526) |
| Opeyemi Victor Omolade | MRes Artificial Intelligence, University of Greater Manchester, UK | [0009-0007-6034-0778](https://orcid.org/0009-0007-6034-0778) |
| Mariam Omolola Oparinde | Research and Doctoral College, University of Greater Manchester, UK | [0009-0007-4167-633X](https://orcid.org/0009-0007-4167-633X) |
| Bisola Kafayat Oyebamiji | Research and Doctoral College, University of Greater Manchester, UK | [0009-0006-1658-1964](https://orcid.org/0009-0006-1658-1964) |

**Contact:** open an issue on this repository.

---

## License

The code is distributed under the MIT License. See [`LICENSE`](LICENSE) for details. The paper is open access under CC BY 4.0 as listed on the IJERT page. The underlying datasets are subject to their providers' own terms of use.

---

## Acknowledgements

Thanks to the providers of the open data used in this study (Kaggle contributor J. Vidal Rodriguez, Copernicus / ECMWF, the UK Office for National Statistics, the Oxford COVID-19 Government Response Tracker and WorldPop), and to the open-source communities behind pandas, scikit-learn, LightGBM, XGBoost, SHAP and Matplotlib.
