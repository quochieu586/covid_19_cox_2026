"""
Utilities to choose and apply the end of the study period (administrative censoring date).

The raw OWID file covers January 2020 - June 2024, but almost no country reaches the RED
level after early 2022 and the time-dependent covariates stop being reported
(total tests: mid-2022, stringency index: end of 2022, vaccination: sparse from 2022).
These helpers

1. summarise, month by month, how many countries are still at risk, how many reach RED
   and how much of the covariate information is actually observed (not imputed);
2. draw the diagnostic figures used to justify the ending point;
3. truncate the survival data at a chosen ending point: countries whose RED transition
   happens after the ending point become censored at the ending point, and countries whose
   first case is after the ending point are removed.
"""
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pandas import DataFrame

RED_THRESHOLD = 250
TDP_COLUMNS = {
    "total_tests_per_thousand": "Total tests per thousand",
    "people_fully_vaccinated_per_hundred": "People fully vaccinated per hundred",
    "stringency_index": "Stringency index",
}

# Validated categorical slots (light surface) + text inks.
C_BLUE, C_ORANGE, C_AQUA, C_GREY = "#257de0", "#f47230", "#00b894", "#666666"
C_TEXT = "#191919"


# ---------------------------------------------------------------------------
# 1. Truncation
# ---------------------------------------------------------------------------
def truncate_owid(owid_df: DataFrame, end_date: str) -> DataFrame:
    """
    Truncate the (raw, not yet imputed) OWID panel at `end_date`.

    `owid_df` holds, for each country, one row per day from the first case until the RED
    event (inclusive) or the original end of follow-up. Keeping the rows with
    date <= end_date is therefore enough: an event after `end_date` simply disappears
    and the country becomes censored at `end_date`.
    """
    df = owid_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] <= pd.Timestamp(end_date)].reset_index(drop=True)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


def truncate_study_period(
    tdp_df: DataFrame, idp_df: DataFrame, end_date: str
) -> Tuple[DataFrame, DataFrame]:
    """
    Truncate the imputed survival datasets at `end_date`.

    Must be called on the files as read from disk, i.e. BEFORE the
    `duration + 1` / `days - 1` shift and before `first_case` is converted to `start_date`.

    Args
    ----
    tdp_df : time-dependent data (iso_code, days, status, covariates), days = 1 on first case.
    idp_df : time-independent data (iso_code, first_case, duration, status, ...).
    end_date : 'YYYY-MM-DD', last calendar day of the study period (inclusive).

    Returns
    -------
    (tdp_df, idp_df) truncated. Countries whose first case is after end_date are dropped.
    """
    end = pd.Timestamp(end_date)
    first_case = pd.to_datetime(idp_df.set_index("iso_code")["first_case"])

    tdp = tdp_df.copy()
    row_date = tdp["iso_code"].map(first_case) + pd.to_timedelta(tdp["days"] - 1, unit="D")
    tdp = tdp[row_date <= end].reset_index(drop=True)

    summary = tdp.groupby("iso_code").agg(duration=("days", "max"), status=("status", "max"))

    idp = idp_df[idp_df["iso_code"].isin(summary.index)].copy()
    idp["duration"] = idp["iso_code"].map(summary["duration"]).astype(int)
    idp["status"] = idp["iso_code"].map(summary["status"]).astype(bool)
    idp = idp.reset_index(drop=True)

    return tdp, idp


# ---------------------------------------------------------------------------
# 2. Summaries
# ---------------------------------------------------------------------------
def country_summary(owid_df: DataFrame) -> DataFrame:
    """One row per country: first case date, last follow-up date, event indicator."""
    df = owid_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    out = df.groupby("iso_code").agg(
        location=("location", "first"),
        first_case=("date", "min"),
        last_date=("date", "max"),
        max_ncspm=("new_cases_smoothed_per_million", "max"),
    )
    out["event"] = out["max_ncspm"] >= RED_THRESHOLD
    out["duration"] = (out["last_date"] - out["first_case"]).dt.days + 1
    return out


def monthly_summary(owid_df: DataFrame) -> DataFrame:
    """
    Calendar-month summary of the risk set.

    Columns: at_risk (countries under follow-up during the month), events (countries reaching
    RED in the month), hazard (events / at_risk), cum_events, and for each time-dependent
    covariate the share of country-days in the risk set with an observed (non-imputed) value.
    """
    df = owid_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")

    cs = country_summary(owid_df)
    ev_month = cs.loc[cs["event"], "last_date"].dt.to_period("M").value_counts()

    agg = {"at_risk": ("iso_code", "nunique")}
    for col in TDP_COLUMNS:
        agg[f"obs_{col}"] = (col, lambda s: s.notna().mean())
    out = df.groupby("month").agg(**agg)

    out["events"] = ev_month.reindex(out.index).fillna(0).astype(int)
    out["hazard"] = out["events"] / out["at_risk"]
    out["cum_events"] = out["events"].cumsum()
    return out


def candidate_table(owid_df: DataFrame, end_dates: Iterable[str]) -> DataFrame:
    """Size of the survival data set for several candidate ending points."""
    rows = []
    for end in end_dates:
        cs = country_summary(truncate_owid(owid_df, end))
        tr = truncate_owid(owid_df, end)
        obs = {
            f"% observed {lab.lower()}": round(100 * tr[col].notna().mean(), 1)
            for col, lab in TDP_COLUMNS.items()
        }
        rows.append(
            {
                "end_date": end,
                "countries": len(cs),
                "events": int(cs["event"].sum()),
                "censored": int((~cs["event"]).sum()),
                "max duration (days)": int(cs["duration"].max()),
                "country-days": len(tr),
                **obs,
            }
        )
    return pd.DataFrame(rows).set_index("end_date")


def kaplan_meier(durations: np.ndarray, events: np.ndarray) -> DataFrame:
    """Plain Kaplan-Meier estimator (avoids a lifelines dependency for plotting)."""
    order = np.argsort(durations)
    d, e = durations[order], events[order].astype(bool)
    times = np.unique(d)
    s, rows = 1.0, [(0, 1.0, len(d), 0)]
    for t in times:
        n = (d >= t).sum()
        k = ((d == t) & e).sum()
        if n > 0 and k > 0:
            s *= 1 - k / n
        rows.append((t, s, n, k))
    return pd.DataFrame(rows, columns=["time", "survival", "at_risk", "events"])


# ---------------------------------------------------------------------------
# 3. Figures
# ---------------------------------------------------------------------------
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=C_GREY, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _mark_ends(ax, end_dates: List[str], chosen: Optional[str], ymax_frac: float = 0.98):
    for end in end_dates:
        x = pd.Timestamp(end)
        is_chosen = end == chosen
        ax.axvline(x, color=C_TEXT if is_chosen else "#999999",
                   linestyle="-" if is_chosen else "--", linewidth=1.4 if is_chosen else 0.9)
        ax.text(x, ymax_frac, (" chosen\n " if is_chosen else " ") + x.strftime("%m/%Y"),
                transform=ax.get_xaxis_transform(), fontsize=8, va="top",
                color=C_TEXT if is_chosen else C_GREY, fontweight="bold" if is_chosen else None)


def plot_calendar_diagnostics(owid_df: DataFrame, end_dates: List[str], chosen: str,
                              save_path: Optional[str] = None):
    """
    Three stacked panels sharing the calendar-time axis:
    (a) countries reaching RED each month, (b) countries still at risk,
    (c) share of country-days with an observed value of each time-dependent covariate.
    """
    ms = monthly_summary(owid_df)
    x = ms.index.to_timestamp()

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    ax = axes[0]
    ax.bar(x, ms["events"], width=24, color=C_ORANGE, align="edge")
    ax.set_ylabel("Countries reaching RED", color=C_TEXT)
    ax.set_title("(a) New RED transitions per month", loc="left", fontsize=11, color=C_TEXT)

    ax = axes[1]
    ax.plot(x, ms["at_risk"], color=C_BLUE, linewidth=2)
    ax.set_ylabel("Countries at risk", color=C_TEXT)
    ax.set_ylim(0, ms["at_risk"].max() * 1.1)
    ax.set_title("(b) Countries still under follow-up (not yet RED)", loc="left",
                 fontsize=11, color=C_TEXT)

    ax = axes[2]
    for (col, lab), c in zip(TDP_COLUMNS.items(), [C_BLUE, C_ORANGE, C_AQUA]):
        ax.plot(x, 100 * ms[f"obs_{col}"], color=c, linewidth=2, label=lab)
    ax.set_ylabel("% country-days observed", color=C_TEXT)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("(c) Covariate information actually reported (before imputation)",
                 loc="left", fontsize=11, color=C_TEXT)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))

    for ax in axes:
        _style(ax)
        _mark_ends(ax, end_dates, chosen)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_cumulative_events(owid_df: DataFrame, end_dates: List[str], chosen: str,
                           save_path: Optional[str] = None):
    """Cumulative share of all observed RED transitions by calendar date."""
    ms = monthly_summary(owid_df)
    x = ms.index.to_timestamp() + pd.offsets.MonthEnd(0)
    total = ms["events"].sum()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.step(x, 100 * ms["cum_events"] / total, where="post", color=C_ORANGE, linewidth=2)
    ax.set_ylabel("% of all RED transitions", color=C_TEXT)
    ax.set_ylim(0, 105)
    for end in end_dates:
        share = 100 * ms.loc[ms.index <= pd.Period(end, "M"), "events"].sum() / total
        ax.annotate(f"{share:.0f}%", (pd.Timestamp(end), share), textcoords="offset points",
                    xytext=(4, -12), fontsize=8, color=C_TEXT)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    _style(ax)
    _mark_ends(ax, end_dates, chosen, ymax_frac=0.5)
    ax.set_title("Cumulative RED transitions over calendar time", loc="left",
                 fontsize=11, color=C_TEXT)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_km_by_end_date(owid_df: DataFrame, end_dates: List[str], chosen: str,
                        cutting_points: Iterable[int] = (240, 1030),
                        save_path: Optional[str] = None):
    """
    Kaplan-Meier curves of time-to-RED (days since first case) for the full data and for the
    chosen ending point, plus the number of countries at risk in analysis time.
    Shows the long flat tail (no events, only censored countries) that the full period adds.
    """
    full_end = pd.to_datetime(owid_df["date"]).max().strftime("%Y-%m-%d")
    variants = [(full_end, "Full period (to " + pd.Timestamp(full_end).strftime("%m/%Y") + ")", C_GREY),
                (chosen, "End " + pd.Timestamp(chosen).strftime("%m/%Y"), C_BLUE)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.4]})
    for end, lab, c in variants:
        cs = country_summary(truncate_owid(owid_df, end))
        km = kaplan_meier(cs["duration"].to_numpy(), cs["event"].to_numpy())
        ax1.step(km["time"], km["survival"], where="post", color=c, linewidth=2,
                 label=f"{lab}: {int(cs['event'].sum())} events / {len(cs)} countries")
        cens = cs[~cs["event"]]
        s_at = np.interp(cens["duration"], km["time"], km["survival"])
        ax1.scatter(cens["duration"], s_at, marker="|", s=60, color=c, linewidths=1)
        grid = np.arange(0, km["time"].max() + 1, 10)
        ax2.plot(grid, [(cs["duration"] >= g).sum() for g in grid], color=c, linewidth=2)

    for cp in cutting_points:
        for ax in (ax1, ax2):
            ax.axvline(cp, color="#999999", linestyle=":", linewidth=1)
        ax1.text(cp, 0.98, f" paper cut-point\n {cp} d", fontsize=8, va="top", color=C_GREY,
                 transform=ax1.get_xaxis_transform())

    ax1.set_ylabel("P(not yet RED)", color=C_TEXT)
    ax1.set_ylim(0, 1.02)
    ax1.legend(frameon=False, fontsize=9, loc="lower left")
    ax1.set_title("Kaplan-Meier time-to-RED (| = censored)", loc="left", fontsize=11, color=C_TEXT)
    ax2.set_ylabel("Countries at risk", color=C_TEXT)
    ax2.set_xlabel("Days since first reported case", color=C_TEXT)
    for ax in (ax1, ax2):
        _style(ax)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
