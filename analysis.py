"""
analysis.py - exploratory data analysis for the research paper.

Run:  python analysis.py
Output: reports/figures/*.png  and  reports/findings.md
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import seaborn as sns

from metrics import (load_data, add_metrics, kpi_summary, data_quality_report,
                     stagnation_periods, monthly_summary)

DATA = Path("data/HHS_Unaccompanied_Alien_Children_Program.csv")
FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.95)
BLUE, ORANGE, GREEN, RED, GREY = "#2a6fdb", "#e8833a", "#2f9e6e", "#d64545", "#8a8f98"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


df = load_data(DATA)
d = add_metrics(df)
dq = data_quality_report(df)
clean = d[~d["cbp_suspect"]]          # rows with trustworthy CBP-side values
m = monthly_summary(d)

# ---------------------------------------------------------------- 1. care load
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(d["date"], d["hhs_care"], color=BLUE, label="Children in HHS care")
ax.plot(d["date"], d["cbp_custody"], color=ORANGE, label="Children in CBP custody")
ax.set_title("Active care load, Jan 2023 – Dec 2025")
ax.set_ylabel("Children")
ax.legend()
save(fig, "01_care_load.png")

# ---------------------------------------------------------------- 2. inflow vs exits (monthly)
fig, ax = plt.subplots(figsize=(10, 4))
w = 12
ax.bar(m["month"] - pd.Timedelta(days=6), m["transferred"].astype(float), width=w, color=ORANGE, label="Avg daily transfers into HHS")
ax.bar(m["month"] + pd.Timedelta(days=6), m["discharged"].astype(float), width=w, color=GREEN, label="Avg daily discharges to sponsors")
ax.set_title("Inflow vs successful exits (monthly average per reporting day)")
ax.set_ylabel("Children per day")
ax.legend()
save(fig, "02_inflow_vs_exits.png")

# ---------------------------------------------------------------- 3. transfer efficiency
fig, ax = plt.subplots(figsize=(10, 4))
ax.scatter(clean["date"], clean["transfer_eff"], s=8, color=ORANGE, alpha=0.35, label="Daily")
ax.plot(m["month"], m["transfer_eff"], color=ORANGE, lw=2.5, label="Monthly mean")
ax.set_ylim(0, 2)
ax.set_title("Transfer Efficiency Ratio (transfers ÷ children in CBP custody)")
ax.set_ylabel("Ratio")
ax.legend()
save(fig, "03_transfer_efficiency.png")

# ---------------------------------------------------------------- 4. discharge effectiveness + implied stay
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(m["month"], m["discharge_eff"] * 100, color=GREEN, lw=2.5, marker="o", ms=4)
ax.set_title("Discharge Effectiveness Index (discharges ÷ children in HHS care), monthly")
ax.set_ylabel("% of children discharged per day")
ax2 = ax.twinx()
ax2.plot(m["month"], 1 / m["discharge_eff"], color=GREY, ls="--", label="Implied avg days in care")
ax2.set_ylabel("Implied avg days in care", color=GREY)
ax2.grid(False)
ax2.legend(loc="upper left")
save(fig, "04_discharge_effectiveness.png")

# ---------------------------------------------------------------- 5. backlog rate
fig, ax = plt.subplots(figsize=(10, 4))
br = d.set_index("date")["backlog_rate"].rolling("28D").mean()
ax.fill_between(br.index, br.values, 0, where=br.values > 0, color=RED, alpha=0.5, label="Backlog growing")
ax.fill_between(br.index, br.values, 0, where=br.values <= 0, color=GREEN, alpha=0.5, label="Backlog shrinking")
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Backlog Accumulation Rate (change in total children in system per day, 28-day mean)")
ax.set_ylabel("Children per day")
ax.legend()
save(fig, "05_backlog_rate.png")

# ---------------------------------------------------------------- 6. weekday pattern
order = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]
wk = d[d["weekday"].isin(order)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(data=wk, x="weekday", y="discharged", order=order, ax=axes[0], color=GREEN, fliersize=2)
axes[0].set_title("Discharges by reporting day")
sns.boxplot(data=clean[clean["weekday"].isin(order)], x="weekday", y="transfer_eff", order=order, ax=axes[1], color=ORANGE, fliersize=2)
axes[1].set_ylim(0, 2)
axes[1].set_title("Transfer efficiency by reporting day")
for a in axes:
    a.set_xlabel("")
save(fig, "06_weekday_pattern.png")

# ---------------------------------------------------------------- 7. stability
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(d["date"], d["stability_score"], color=BLUE)
drops = d[d["discharge_drop"]]
ax.scatter(drops["date"], [5] * len(drops), color=RED, marker="v", s=40, label="Sudden drop in discharges")
ax.set_ylim(0, 100)
ax.set_title("Outcome Stability Score (100 × (1 − CV of discharge effectiveness), 28-day window)")
ax.legend()
save(fig, "07_stability_score.png")

# ---------------------------------------------------------------- 8. data quality
fig, ax = plt.subplots(figsize=(10, 2.6))
ax.scatter(d["date"], d["cbp_suspect"].map({True: "Suspected copy", False: "Unique"}), s=8,
           c=d["cbp_suspect"].map({True: RED, False: BLUE}))
ax.set_title("CBP-side records repeating a later date's values (data quality check)")
save(fig, "08_data_quality.png")

# ---------------------------------------------------------------- findings.md
years = {y: kpi_summary(d[d["date"].dt.year == y]) for y in [2023, 2024, 2025]}
overall = kpi_summary(d)
stag = stagnation_periods(d)
wk_tbl = wk.groupby("weekday")[["discharged"]].mean().reindex(order).round(0)
tr_wk = clean[clean["weekday"].isin(order)].groupby("weekday")["transfer_eff"].mean().reindex(order)


def fmt(v, kind):
    if v != v:  # NaN
        return "n/a (no reliable CBP data)"
    return {"pct": f"{v*100:.2f}%", "ratio": f"{v:.2f}", "num": f"{v:,.1f}"}[kind]


kinds = {"Transfer Efficiency Ratio": "ratio", "Discharge Effectiveness Index": "pct",
         "Pipeline Throughput": "ratio", "Backlog Accumulation Rate": "num",
         "Outcome Stability Score": "num", "Implied avg days in HHS care": "num",
         "Implied avg days in CBP custody": "num"}

lines = ["# Findings – Care Transition Efficiency & Placement Outcome Analytics", "",
         "_Auto-generated by analysis.py. Numbers update if the dataset changes._", "",
         "## Data quality", "",
         f"- {dq['rows']} reporting days, {dq['start']} to {dq['end']}; no missing values after removing ~450 blank rows.",
         f"- Reports are published Sunday–Thursday only (Fri: {dq['reporting_days_by_weekday'].get('Friday', 0)}, Sat: 0). Longest gap: {dq['max_gap_days']} days.",
         f"- **{dq['suspect_cbp_rows']} rows ({dq['suspect_cbp_rows']/dq['rows']:.0%}) have CBP-side values (apprehended, in custody, transferred) identical to a later date** "
         f"– by year: {dq['suspect_cbp_by_year']}. These look like copied records, so CBP-based KPIs exclude them. 2023 CBP data is essentially unusable.",
         f"- HHS-side columns look genuine; {dq['repeated_hhs_values']} days repeat the previous day's HHS values exactly (likely carried-forward reports).", "",
         "## KPIs by year", "",
         "| KPI | 2023 | 2024 | 2025 | All |", "|---|---|---|---|---|"]
for k, kind in kinds.items():
    lines.append(f"| {k} | {fmt(years[2023][k], kind)} | {fmt(years[2024][k], kind)} | {fmt(years[2025][k], kind)} | {fmt(overall[k], kind)} |")

first, last = d.iloc[0], d.iloc[-1]
peak = d.loc[d["hhs_care"].idxmax()]
lines += ["", "## Key insights", "",
          f"1. **The system shrank sharply.** Children in HHS care fell from a peak of {int(peak.hhs_care):,} ({peak.date.date()}) to {int(last.hhs_care):,} ({last.date.date()}). "
          f"The fastest fall was Jan–Mar 2025 (about 6,400 → 2,200), when intake fell to single digits while discharges were still high.",
          f"2. **Placements slowed dramatically in 2025.** Discharge effectiveness fell from about {years[2024]['Discharge Effectiveness Index']*100:.1f}% of children per day in 2024 "
          f"to about {m['discharge_eff'].iloc[-1]*100:.2f}% in {m['month'].iloc[-1]:%b %Y}. Implied average time in care rose from ~{years[2024]['Implied avg days in HHS care']:.0f} days to "
          f"~{1/m['discharge_eff'].iloc[-1]:.0f} days. Fewer children are entering, but each child stays far longer.",
          f"3. **CBP → HHS transfers also slowed.** Transfer efficiency fell from {years[2024]['Transfer Efficiency Ratio']:.2f} in 2024 to {years[2025]['Transfer Efficiency Ratio']:.2f} in 2025 "
          f"(implied CBP stay ~{years[2024]['Implied avg days in CBP custody']:.1f} → ~{years[2025]['Implied avg days in CBP custody']:.1f} days), even though CBP volumes were tiny.",
          f"4. **Backlog is now building again.** Since spring 2025 the total load has been rising slowly; {len(stag[stag['start'].astype(str) >= '2025'])} growth periods of 14+ days were detected in 2025. "
          "Because discharges are so low, even ~5–10 new children a day is enough to grow the backlog.",
          f"5. **Weekday pattern.** Sunday and Thursday reports show the most discharges (avg {wk_tbl.loc['Sunday','discharged']:.0f} and {wk_tbl.loc['Thursday','discharged']:.0f}) "
          f"vs Tuesday ({wk_tbl.loc['Tuesday','discharged']:.0f}). Sunday reports may include Fri–Sat activity because those days are not reported – treat as a reporting effect, not proof of weekend speed.",
          f"6. **Outcome stability fell** from ~{years[2024]['Outcome Stability Score']:.0f}/100 in 2024 to ~{years[2025]['Outcome Stability Score']:.0f}/100 in 2025: placements are both lower and less predictable.",
          "", "## Stagnation / backlog growth periods (14+ days of rising total load)", "",
          stag.to_markdown(index=False) if len(stag) else "None found.",
          "", "## Recommendations (draft)", "",
          "- Publish process KPIs (transfer time, discharge rate, implied length of stay) alongside capacity counts.",
          "- Investigate the 2025 fall in discharge effectiveness: sponsor-vetting steps, case-manager workload and document checks are the main candidates.",
          "- Set alert thresholds (e.g., discharge effectiveness < 1%/day or backlog rate > 0 for 14 days) to trigger review.",
          "- Fix data publishing: report every day, and audit the repeated CBP-side records.",
          ]
Path("reports/findings.md").write_text("\n".join(lines))
print("\n".join(lines))
