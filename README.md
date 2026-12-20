# Care Transition Efficiency & Placement Outcome Analytics

Unified Mentor – Data Analyst Internship project
Dataset: HHS Unaccompanied Alien Children (UAC) Program, Jan 2023 – Dec 2025 (720 reporting days)

## Project structure

```
uac_project/
├── data/HHS_Unaccompanied_Alien_Children_Program.csv   raw data
├── metrics.py      data cleaning + all KPI formulas (single source of truth)
├── analysis.py     EDA → reports/figures/*.png and reports/findings.md
├── app.py          Streamlit dashboard
├── requirements.txt
└── reports/
    ├── findings.md     numbers + insights for the research paper
    └── figures/        8 charts for the paper
```

## How to run

```bash
pip install -r requirements.txt
python analysis.py          # creates charts + findings.md
streamlit run app.py        # opens the dashboard at http://localhost:8501
```

## Cleaning steps (metrics.load_data)

1. Removed ~450 fully blank rows at the end of the file.
2. Parsed dates like "December 21, 2025"; sorted oldest → newest.
3. Converted numbers like "2,484" to integers.
4. Removed duplicate dates.
5. **Flagged 252 suspected copied CBP records**: rows where apprehended, in-custody and transferred values exactly repeat a later date. These are excluded from CBP-based KPIs (toggle in the app).

## KPI definitions

| KPI | Formula | Meaning |
|---|---|---|
| Transfer Efficiency Ratio | transferred ÷ children in CBP custody | Speed of CBP → HHS movement (1 ÷ ratio ≈ avg days in CBP) |
| Discharge Effectiveness Index | discharged ÷ children in HHS care | Daily share placed with sponsors (1 ÷ index ≈ avg days in care) |
| Pipeline Throughput | Σ discharged ÷ Σ apprehended | > 1 system draining, < 1 filling up |
| Backlog Accumulation Rate | Δ(CBP + HHS load) ÷ Δdays | Children added to the system per day |
| Outcome Stability Score | 100 × (1 − CV of discharge effectiveness), rolling window | Consistency of placements (100 = perfectly steady) |

## Dashboard features

- Date range, rolling window, and suspected-record toggle
- Ratio metric toggle (transfer / discharge / throughput)
- Threshold sliders with visual alerts
- Tabs: Pipeline flow (Sankey + load), Efficiency panels, Bottlenecks, Outcome trends, Data & quality
- CSV upload for newer data and CSV download of computed metrics

## Limitations

- No Friday/Saturday reports, so the weekday-vs-weekend comparison is Sunday vs weekdays and may reflect reporting batches.
- Counts are aggregates; "implied days" are estimates (Little's Law style), not individual case durations.
- 2023 CBP-side data is mostly suspected copies, so CBP metrics are reliable only from 2024.
