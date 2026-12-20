"""
metrics.py - data cleaning and KPI calculations for the
Care Transition Efficiency & Placement Outcome Analytics project.

Every other file (analysis.py, app.py) imports from here, so each
KPI is defined in exactly one place.
"""
import numpy as np
import pandas as pd

# Short names used throughout the code
COLS = {
    "date": "Date",
    "apprehended": "Children apprehended and placed in CBP custody",
    "cbp_custody": "Children in CBP custody",
    "transferred": "Children transferred out of CBP custody",
    "hhs_care": "Children in HHS Care",
    "discharged": "Children discharged from HHS Care",
}
NUMERIC = ["apprehended", "cbp_custody", "transferred", "hhs_care", "discharged"]


def _match_column(name: str) -> str:
    """Map a raw column header to a short name (robust to '*' and spacing)."""
    n = name.lower().strip()
    if n.startswith("date"):
        return "date"
    if "apprehended" in n:
        return "apprehended"
    if "transferred" in n:
        return "transferred"
    if "discharged" in n:
        return "discharged"
    if "hhs" in n:
        return "hhs_care"
    if "cbp" in n:
        return "cbp_custody"
    raise ValueError(f"Unrecognised column: {name}")


# ---------------------------------------------------------------- cleaning
def load_data(path_or_buffer) -> pd.DataFrame:
    """Read the raw CSV and return a clean, date-sorted DataFrame.

    Cleaning steps
    1. Drop fully blank rows (the raw file has ~450 empty trailing rows).
    2. Rename columns to short names.
    3. Parse 'December 21, 2025' style dates.
    4. Convert '2,484' style numbers to integers.
    5. Remove duplicate dates and sort oldest -> newest.
    6. Flag suspected copied CBP-side records (see flag_suspect_intake).
    """
    raw = pd.read_csv(path_or_buffer, thousands=",")
    raw = raw.dropna(how="all")
    raw.columns = [_match_column(c) for c in raw.columns]

    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="mixed", errors="coerce")
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.drop_duplicates(subset="date", keep="first")
    df = df.sort_values("date").reset_index(drop=True)
    df[NUMERIC] = df[NUMERIC].astype("Int64")
    df = flag_suspect_intake(df)
    return df


def flag_suspect_intake(df: pd.DataFrame) -> pd.DataFrame:
    """Flag rows whose three CBP-side values (apprehended, in custody,
    transferred) exactly repeat a LATER date's values.

    Three identical counts on two different dates is very unlikely by
    chance, so the earlier copy is treated as a suspected data-entry /
    copy error. HHS-side columns are not affected.
    """
    key = df["apprehended"].astype(str) + "|" + df["cbp_custody"].astype(str) + "|" + df["transferred"].astype(str)
    # duplicated(keep='last') marks every occurrence except the latest one
    df["cbp_suspect"] = key.duplicated(keep="last")
    return df


def data_quality_report(df: pd.DataFrame) -> dict:
    """Simple numbers for the 'Data quality' section of the paper."""
    gaps = df["date"].diff().dt.days
    return {
        "rows": len(df),
        "start": df["date"].min().date(),
        "end": df["date"].max().date(),
        "missing_values": int(df[NUMERIC].isna().sum().sum()),
        "reporting_days_by_weekday": df["date"].dt.day_name().value_counts().to_dict(),
        "max_gap_days": int(gaps.max()),
        "suspect_cbp_rows": int(df["cbp_suspect"].sum()),
        "suspect_cbp_by_year": df[df["cbp_suspect"]].groupby(df["date"].dt.year).size().to_dict(),
        "repeated_hhs_values": int((df[["hhs_care", "discharged"]].diff().abs().sum(axis=1) == 0).sum()),
    }


# ---------------------------------------------------------------- metrics
def _safe_div(a, b):
    a = a.astype(float)
    b = b.astype(float)
    return np.where(b > 0, a / b, np.nan)


def add_metrics(df: pd.DataFrame, window: str = "28D") -> pd.DataFrame:
    """Add daily process metrics. `window` is a time window for rolling
    calculations (time-based because the data skips Fridays/Saturdays)."""
    d = df.copy()

    # 1. Transfer Efficiency Ratio = transfers / children in CBP custody
    d["transfer_eff"] = _safe_div(d["transferred"], d["cbp_custody"])

    # 2. Discharge Effectiveness = discharges / children in HHS care
    d["discharge_eff"] = _safe_div(d["discharged"], d["hhs_care"])

    # 3. Pipeline Throughput = exits / entries (7-day sums smooth daily noise)
    r7 = d.set_index("date")[["apprehended", "discharged"]].astype(float).rolling("7D").sum()
    d["throughput_7d"] = _safe_div(r7["discharged"].values, r7["apprehended"].values)
    d["throughput_daily"] = _safe_div(d["discharged"], d["apprehended"])

    # 4. Backlog: total children in the system and how fast it changes
    d["total_load"] = d["cbp_custody"].astype(float) + d["hhs_care"].astype(float)
    days = d["date"].diff().dt.days
    d["backlog_rate"] = d["total_load"].diff() / days          # children per day (+ = growing)
    d["net_flow"] = d["apprehended"].astype(float) - d["discharged"].astype(float)  # inflow - exits on report day

    # 5. Outcome Stability Score = 100 x (1 - coefficient of variation) of discharge effectiveness
    roll = d.set_index("date")["discharge_eff"].rolling(window, min_periods=5)
    cv = (roll.std() / roll.mean()).values
    d["stability_score"] = np.clip(100 * (1 - cv), 0, 100)

    # Calendar helpers
    d["weekday"] = d["date"].dt.day_name()
    d["is_weekend"] = d["date"].dt.dayofweek >= 5
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()

    # Sudden drops: discharge effectiveness more than 2 std below its rolling mean
    m = d.set_index("date")["discharge_eff"].rolling(window, min_periods=5)
    d["discharge_drop"] = (d["discharge_eff"].values < (m.mean() - 2 * m.std()).values)
    return d


def kpi_summary(d: pd.DataFrame, exclude_suspect: bool = True) -> dict:
    """Headline KPIs for a (filtered) period."""
    cbp = d[~d["cbp_suspect"]] if exclude_suspect else d
    span_days = max((d["date"].max() - d["date"].min()).days, 1)
    return {
        "Transfer Efficiency Ratio": float(cbp["transfer_eff"].mean()),
        "Discharge Effectiveness Index": float(d["discharge_eff"].mean()),
        "Pipeline Throughput": float(cbp["discharged"].sum() / cbp["apprehended"].sum()) if cbp["apprehended"].sum() else np.nan,
        "Backlog Accumulation Rate": float((d["total_load"].iloc[-1] - d["total_load"].iloc[0]) / span_days),
        # average of the rolling score = how consistent placements are month to month
        "Outcome Stability Score": float(d["stability_score"].mean()),
        # extra, easy-to-explain derived numbers
        "Implied avg days in HHS care": float(1 / d["discharge_eff"].mean()) if d["discharge_eff"].mean() else np.nan,
        "Implied avg days in CBP custody": float(1 / cbp["transfer_eff"].mean()) if cbp["transfer_eff"].mean() else np.nan,
    }


def stagnation_periods(d: pd.DataFrame, min_days: int = 14) -> pd.DataFrame:
    """Periods where the total load kept growing (backlog building up)
    for at least `min_days` calendar days."""
    s = d[["date", "total_load"]].dropna().copy()
    s["growing"] = s["total_load"].rolling(3, min_periods=1).mean().diff() > 0
    s["block"] = (s["growing"] != s["growing"].shift()).cumsum()
    out = []
    for _, g in s[s["growing"]].groupby("block"):
        length = (g["date"].iloc[-1] - g["date"].iloc[0]).days
        if length >= min_days:
            out.append({
                "start": g["date"].iloc[0].date(),
                "end": g["date"].iloc[-1].date(),
                "days": length,
                "load_start": int(g["total_load"].iloc[0]),
                "load_end": int(g["total_load"].iloc[-1]),
                "children_added": int(g["total_load"].iloc[-1] - g["total_load"].iloc[0]),
            })
    return pd.DataFrame(out)


def monthly_summary(d: pd.DataFrame, exclude_suspect: bool = True) -> pd.DataFrame:
    base = d.copy()
    if exclude_suspect:
        for c in ["apprehended", "cbp_custody", "transferred", "transfer_eff"]:
            base.loc[base["cbp_suspect"], c] = np.nan
    base[["apprehended", "cbp_custody", "transferred", "hhs_care", "discharged"]] = base[["apprehended", "cbp_custody", "transferred", "hhs_care", "discharged"]].astype(float)
    m = base.groupby("month").agg(
        apprehended=("apprehended", "mean"),
        transferred=("transferred", "mean"),
        discharged=("discharged", "mean"),
        hhs_care=("hhs_care", "mean"),
        transfer_eff=("transfer_eff", "mean"),
        discharge_eff=("discharge_eff", "mean"),
        report_days=("date", "count"),
    ).reset_index()
    m["discharge_eff_mom_change"] = m["discharge_eff"].pct_change()
    return m
