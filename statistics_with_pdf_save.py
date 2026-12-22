"""Descriptive statistics over summary_data/ -> per-topic CSVs + PDFs.

Design rules (2026-10, see modules/stats_utils.py for the reasoning):

  * Pedestrians are clustered in cities. Every group rate is published with its n, its
    number of cities, and a cluster-robust t 95% CI with cities as clusters (blank at 0 or
    100 percent). Pearson r has a cluster-bootstrap CI (whole cities resampled). A rate
    resting on fewer than MIN_N observations or MIN_CLUSTERS cities is written BLANK
    (the Visualizer importer skips blank cells) with its n still shown.
  * NA is not 0. risky_crossing is NA when no signal state was observed; every rate is
    computed over its own non-missing subset, never after listwise deletion on another
    column.
  * Continent tables weight each CITY equally (mean of city rates). Pooling pedestrians
    let one busy video decide a continent: Manila alone is 358 of 1371 rows.
  * Measured and imported quantities are never mixed in one column. crossing_time and
    crossing_speed in all_video_info.csv are city constants imported from an external
    study (crossing_*.csv); the measured counterpart is measured_crossing_speed_mps.
  * City-level correlations are computed on ONE ROW PER CITY. Socio-economic covariates
    are constant within a city, so correlating them over video rows counts a city with
    three videos three times. City rates are pooled from pedestrian rows. A pair of
    country-level covariates uses one row per country. A pair with one country-level
    variable has a p-value clustered by country.

Column names consumed by PedX-Visualizer/scripts/aggregate-csv-data.js are preserved;
added columns (<metric>_n, _n_clusters, _ci_low, _ci_high) are ignored by it.
Inferential models (GEE / mixed models, variance partition) live in
statistics_inferential.py.
"""

import itertools
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

from modules.paths import SUMMARY_ROOT
from modules.provenance import git_state, utc_now
from modules.quality import apply_metric_policy
from modules.stats_utils import (
    AGE_LABELS,
    MIN_CLUSTERS,
    MIN_CLUSTERS_FOR_CI,
    MIN_N,
    age_band,
    bh_fdr,
    city_cluster_id,
    city_level,
    cluster_corr_ci,
    drop_conflicting_videos,
    rate_columns,
    rate_with_ci,
)

OUT = SUMMARY_ROOT
# No CreationDate: identical results give byte-identical PDFs, so the tracked summary_data/
# history only changes when the numbers do.
PDF_METADATA = {"CreationDate": None}
# A video's measured crossing speed is used only when it rests on at least this many
# crossers (Milan's 4.19 m/s rests on 3).
MIN_SPEED_CROSSERS = 5
# risky_crossing_ratio is evidence-positive and must be gated on coverage (see
# modules/risky_crossing/risky_crossing.py). Below this share of determinable crossings
# the ratio rests on a subsample biased toward detector-friendly scenes.
MIN_RISKY_COVERAGE = 0.25
# A city contributes to a continent rate or a city correlation only with this many observations.
MIN_CITY_N = 5
# City-level correlations need at least this many cities with both values.
MIN_CITIES_CORR = 8
COUNTRY_COVARIATES = ["population_country", "traffic_mortality", "literacy_rate", "avg_height",
                      "med_age", "gini"]
CROSSWALK_VALIDITY_NOTE = "Presence validation does not validate geometry or global transfer; only eligible observations are included."



def _rate_schema(label, metrics):
    return list(label) + [metric + suffix for metric in metrics for suffix in ("", "_n", "_n_clusters", "_ci_low", "_ci_high")]


EMPTY_SCHEMAS = {
    "gender_stats.csv": _rate_schema(["gender"], ["risky_crossing", "run_red_light"]),
    "age_stats.csv": _rate_schema(["age"], ["risky_crossing", "run_red_light"]),
    "clothing_stats.csv": _rate_schema(["clothing_type"], ["risky_crossing_rate(%)", "run_red_light_rate(%)"]),
    "accident_road_condition_stats.csv": _rate_schema(["environment_factor"], ["risky_crossing_rate(%)", "run_red_light_rate(%)"]),
    "phone_stats.csv": _rate_schema(["accessory"], ["risky_crossing_rate(%)", "run_red_light_rate(%)"]),
    "carried_items_stats.csv": _rate_schema(["accessory"], ["risky_crossing_rate(%)", "run_red_light_rate(%)"]),
    "vehicle_stats.csv": _rate_schema(["vehicle_type"], ["risky_crossing_rate(%)", "run_red_light_rate(%)"]),
    "road_corr.csv": _rate_schema(["index"], ["risky_crossing", "run_red_light"]),
    "weather_daytime_stats.csv": _rate_schema(["weather", "daytime"], ["run_red_light_prob", "risky_crossing_prob"]),
    "continent_stats.csv": _rate_schema(["continent"], ["risky_crossing_rate(%)", "run_red_light_rate(%)"]),
    "crosswalk_coeff.csv": _rate_schema(["continent"], ["crosswalk_usage_ratio", "crosswalk_prob"]) + ["validity_note", "crosswalk_coeff"],
    "crossing_stats.csv": _rate_schema(["continent"], ["avg_crossing_speed"]) + ["avg_decision_time", "avg_decision_time_n_clusters", "imported_crossing_speed", "imported_crossing_speed_n_clusters", "crossing_speed_source", "decision_time_source"],
    "city_correlations.csv": ["var_x", "var_y", "spearman_rho", "p_value", "n_cities", "q_value_bh",
                              "n_countries", "unit"],
}


def save_csv(df, filename):
    if df.empty and not len(df.columns):
        df = pd.DataFrame(columns=EMPTY_SCHEMAS.get(os.path.basename(filename), ["status"]))
    df = df.copy()
    df["analysis_scope"] = "experimental" if os.environ.get("PEDX_INCLUDE_EXPERIMENTAL") == "1" else "validated"
    df.to_csv(filename, index=False, encoding="utf-8")
    print(f"CSV saved: {filename}")


def remove_stale(filename):
    """A skipped figure must not leave the figure of an earlier run next to the new CSV."""
    if os.path.exists(filename):
        os.remove(filename)


def save_bar_chart_pdf(df, x_col, y_cols, filename, title="Bar Chart", ylabel="Rate"):
    """Grouped bars with clustered CI error bars and n under each bar.

    Blank (under-powered) cells are drawn as an empty slot labelled with their n, so a
    missing bar is visibly 'not enough data', not 'zero'.
    """
    if df is None or df.empty or x_col not in df.columns:
        print(f"PDF skipped (no data): {filename}")
        remove_stale(filename)
        return
    y_cols = [c for c in y_cols if c in df.columns]
    if not y_cols:
        print(f"PDF skipped (no metric columns): {filename}")
        remove_stale(filename)
        return

    x = np.arange(len(df))
    width = 0.8 / len(y_cols)
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(df) * len(y_cols) + 3), 6))
    for i, col in enumerate(y_cols):
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        pos = x + (i - (len(y_cols) - 1) / 2) * width
        lo_col, hi_col = f"{col}_ci_low", f"{col}_ci_high"
        yerr = None
        if lo_col in df.columns and hi_col in df.columns:
            lo = pd.to_numeric(df[lo_col], errors="coerce").to_numpy(float)
            hi = pd.to_numeric(df[hi_col], errors="coerce").to_numpy(float)
            yerr = np.vstack([np.nan_to_num(np.clip(vals - lo, 0, None)),
                              np.nan_to_num(np.clip(hi - vals, 0, None))])
        ax.bar(pos, np.nan_to_num(vals), width, yerr=yerr, capsize=3, label=col)
        n_col, k_col = f"{col}_n", f"{col}_n_clusters"
        ns = df[n_col] if n_col in df.columns else [None] * len(df)
        ks = df[k_col] if k_col in df.columns else [None] * len(df)
        for p, v, n, k in zip(pos, vals, ns, ks):
            # k = number of cities behind the bar; no error bar is drawn below 5 cities,
            # so k is what tells the reader a bar rests on two or three cities.
            n_txt = f"n={int(n)}" if n is not None and pd.notna(n) else ""
            if k is not None and pd.notna(k):
                n_txt += f"\nk={int(k)}"
            txt = f"{v:.2f}\n{n_txt}" if np.isfinite(v) else f"(too few)\n{n_txt}"
            ax.annotate(txt, (p, np.nan_to_num(v)), ha="center", va="bottom", fontsize=7,
                        xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x)
    ax.set_xticklabels(df[x_col].astype(str), rotation=45, ha="right")
    ax.set_title(title + "\n(error bars: 95% CI clustered on cities; a blank CI draws none)")
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    with PdfPages(filename, metadata=PDF_METADATA) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print(f"PDF saved: {filename}")


_with_cluster = city_cluster_id  # shared with statistics_inferential.py


RATE_METRICS = ["risky_crossing", "run_red_light"]
PCT_NAMES = {"risky_crossing": "risky_crossing_rate(%)", "run_red_light": "run_red_light_rate(%)"}


def rates_for_masks(df, label_col, masks, *, pct=True):
    """One row per (label, boolean mask) with clustered rates for RATE_METRICS."""
    rows = []
    for label, mask in masks:
        sub = df[mask]
        if sub.empty:
            continue
        row = {label_col: label}
        row.update(rate_columns(sub, RATE_METRICS, "cluster", scale=100.0 if pct else 1.0,
                                names=PCT_NAMES if pct else None))
        rows.append(row)
    return pd.DataFrame(rows)


def city_weighted_row(frame, metrics, *, scale=1.0, names=None, min_city_n=MIN_CITY_N,
                      bounds=(0.0, 1.0)):
    """Mean of per-city rates (each city weighted equally) with a t interval over cities.

    `<m>_n` is the number of observations behind the cities used; `<m>_n_clusters` the
    number of cities that met `min_city_n`.
    """
    names = names or {}
    row = {}
    for m in metrics:
        col = names.get(m, m)
        vals = pd.to_numeric(frame[m], errors="coerce")
        g = pd.DataFrame({"v": vals, "c": frame["cluster"]}).dropna().groupby("c")["v"]
        per_city = g.mean()[g.count() >= min_city_n]
        n_obs = int(g.count()[g.count() >= min_city_n].sum())
        r = rate_with_ci(per_city.values, per_city.index, scale=scale, min_n=MIN_CLUSTERS,
                         bounds=bounds)
        row[col] = r["estimate"]
        row[f"{col}_n"] = n_obs
        row[f"{col}_n_clusters"] = r["n_clusters"]
        row[f"{col}_ci_low"] = r["ci_low"]
        row[f"{col}_ci_high"] = r["ci_high"]
    return row


def pooled_city_rates(ped, vid):
    """Events / determined pedestrians per city; blank below MIN_CITY_N.

    Risky crossing only counts videos with at least MIN_RISKY_COVERAGE determinable crossings.
    """
    covered = vid.loc[vid["risky_crossing_coverage"] >= MIN_RISKY_COVERAGE, "video_name"]
    frame = ped[["cluster"] + RATE_METRICS].copy()
    frame["risky_crossing"] = frame["risky_crossing"].where(ped["city_link"].isin(covered))
    grouped = frame.groupby("cluster")[RATE_METRICS]
    rates = grouped.mean().where(grouped.count() >= MIN_CITY_N)
    return rates.rename(columns={m: f"{m}_ratio" for m in RATE_METRICS})


def _clustered_spearman(sub, a, b):
    """Spearman rho over city rows, with a p-value clustered by country (t, countries - 1 df)."""
    z = sub[[a, b]].rank()
    z = (z - z.mean()) / z.std(ddof=0)
    fit = sm.OLS(z[b].to_numpy(), sm.add_constant(z[a].to_numpy())).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(sub["country"])[0]}, use_t=True)
    return float(fit.params[1]), float(fit.pvalues[1])


def city_correlations(city, var_list, pedx):
    """Spearman correlation of every pair; BH q-values over the pairs with a PedX metric.

    `city` holds one row per city and a `country` column.
    """
    rows = []
    for a, b in itertools.combinations(var_list, 2):
        n_country_vars = (a in COUNTRY_COVARIATES) + (b in COUNTRY_COVARIATES)
        sub = city[[a, b, "country"]].dropna(subset=[a, b])
        if n_country_vars:
            sub = sub.dropna(subset=["country"])
        n_cities, n_countries = len(sub), sub["country"].nunique()
        if n_country_vars == 2:
            sub = sub.groupby("country", as_index=False)[[a, b]].mean()
        rho = p = None
        enough = n_cities >= MIN_CITIES_CORR if n_country_vars < 2 else len(sub) >= MIN_CITIES_CORR
        if n_country_vars == 1:
            enough = enough and n_countries >= MIN_CLUSTERS_FOR_CI
        if enough and sub[a].nunique() > 1 and sub[b].nunique() > 1:
            if n_country_vars == 1:
                rho, p = _clustered_spearman(sub, a, b)
            else:
                res = stats.spearmanr(sub[a], sub[b])
                rho, p = float(res.statistic), float(res.pvalue)
        rows.append({"var_x": a, "var_y": b, "spearman_rho": rho, "p_value": p,
                     "n_cities": n_cities, "n_countries": n_countries,
                     "unit": "country" if n_country_vars == 2 else "city"})
    out = pd.DataFrame(rows, columns=EMPTY_SCHEMAS["city_correlations.csv"][:5]
                       + ["n_countries", "unit"])
    family = out["var_x"].isin(pedx) | out["var_y"].isin(pedx)
    out["q_value_bh"] = bh_fdr(out["p_value"].where(family))
    out = out.reindex(columns=EMPTY_SCHEMAS["city_correlations.csv"])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)

    # ========== 1. duration of videos and analysis ==========
    df = pd.read_csv(f"{OUT}/all_time_info.csv")
    df["duration_minutes"] = df["duration_seconds"] / 60
    df["analysis_minutes"] = df["analysis_seconds"] / 60
    stats_minutes = df[["duration_minutes", "analysis_minutes"]].agg(["mean", "std"])
    print(stats_minutes)
    save_csv(stats_minutes.reset_index(), f"{OUT}/time_stats.csv")
    save_bar_chart_pdf(stats_minutes.reset_index(), "index", ["duration_minutes", "analysis_minutes"],
                       f"{OUT}/time_stats.pdf", "Video Duration vs Analysis Time", "minutes")

    experimental = os.environ.get("PEDX_INCLUDE_EXPERIMENTAL") == "1"
    ped = _with_cluster(apply_metric_policy(pd.read_csv(f"{OUT}/all_pedestrian_info.csv", encoding="utf-8"), include_experimental=experimental))
    vid = _with_cluster(apply_metric_policy(pd.read_csv(f"{OUT}/all_video_info.csv", encoding="utf-8"), include_experimental=experimental))
    n_videos, n_cities, n_pedestrians = len(vid), vid["cluster"].nunique(), len(ped)
    ped, vid = (f.copy() for f in drop_conflicting_videos(ped, vid))
    for col in RATE_METRICS:
        ped[col] = pd.to_numeric(ped[col], errors="coerce")
    # -1 is the pipeline's code for "not observed" in these two columns.
    for col in ["avg_vehicle_total", "avg_road_width"]:
        ped[col] = pd.to_numeric(ped[col], errors="coerce").where(lambda s: s >= 0)

    # ========== 2. gender ==========
    rows = []
    for g, grp in ped.dropna(subset=["gender"]).groupby("gender"):
        row = {"gender": g}
        row.update(rate_columns(grp, RATE_METRICS, "cluster"))
        rows.append(row)
    gender_stats = pd.DataFrame(rows)
    print(gender_stats)
    save_csv(gender_stats, f"{OUT}/gender_stats.csv")
    save_bar_chart_pdf(gender_stats, "gender", RATE_METRICS, f"{OUT}/gender_stats.pdf",
                       "Risky Crossing & Red Light Violation Rate by Gender", "rate")

    # ========== 3. age (life-stage bands; ages are model-inferred) ==========
    ped["age_band"] = age_band(ped["age"])
    rows = []
    for band in AGE_LABELS:
        grp = ped[ped["age_band"] == band]
        if grp.empty:
            continue
        row = {"age": band}
        row.update(rate_columns(grp, RATE_METRICS, "cluster"))
        rows.append(row)
    age_stats = pd.DataFrame(rows)
    print(age_stats)
    save_csv(age_stats, f"{OUT}/age_stats.csv")
    save_bar_chart_pdf(age_stats, "age", RATE_METRICS, f"{OUT}/age_stats.pdf",
                       "Risky Crossing & Red Light Violation Rate by Age Band", "rate")

    # ========== 4. clothing ==========
    clothing_groups = {
        "shirt": ["short_sleeved_shirt", "long_sleeved_shirt"],
        "outerwear": ["short_sleeved_outwear", "long_sleeved_outwear"],
        "dress": ["short_sleeved_dress", "long_sleeved_dress", "vest_dress", "sling_dress"],
        "vest": ["vest"],
        "sling": ["sling"],
        "shorts": ["shorts"],
        "trousers": ["trousers"],
        "skirt": ["skirt"],
    }
    masks = [(name, ped[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1) > 0)
             for name, cols in clothing_groups.items()]
    results_df = rates_for_masks(ped, "clothing_type", masks)
    print(results_df)
    save_csv(results_df, f"{OUT}/clothing_stats.csv")
    save_bar_chart_pdf(results_df, "clothing_type", list(PCT_NAMES.values()), f"{OUT}/clothing_stats.pdf",
                       "Risky Crossing & Red Light Violation Rate by Clothing", "%")

    # ========== 5. accident and road condition ==========
    env_cols = ["police_car", "arrow_board", "cones", "accident", "crack", "potholes"]
    masks = [(c, pd.to_numeric(ped[c], errors="coerce") == 1) for c in env_cols]
    results_df = rates_for_masks(ped, "environment_factor", masks)
    print(results_df)
    save_csv(results_df, f"{OUT}/accident_road_condition_stats.csv")
    save_bar_chart_pdf(results_df, "environment_factor", list(PCT_NAMES.values()),
                       f"{OUT}/accident_road_condition_stats.pdf",
                       "Risky Crossing & Red Light Violation Rate by Environment", "%")

    # ========== 6. phone ==========
    results_df = rates_for_masks(ped, "accessory",
                                 [("phone_using", pd.to_numeric(ped["phone_using"], errors="coerce") == 1)])
    print(results_df)
    save_csv(results_df, f"{OUT}/phone_stats.csv")
    save_bar_chart_pdf(results_df, "accessory", list(PCT_NAMES.values()), f"{OUT}/phone_stats.pdf",
                       "Risky Crossing & Red Light Violation Rate by Phone", "%")

    # ========== 7. carried items ==========
    carried_cols = ["backpack", "umbrella", "handbag", "suitcase"]
    masks = [(c, pd.to_numeric(ped[c], errors="coerce") == 1) for c in carried_cols]
    results_df = rates_for_masks(ped, "accessory", masks)
    print(results_df)
    save_csv(results_df, f"{OUT}/carried_items_stats.csv")
    save_bar_chart_pdf(results_df, "accessory", list(PCT_NAMES.values()), f"{OUT}/carried_items_stats.pdf",
                       "Risky Crossing & Red Light Violation Rate by Carried Items", "%")

    # ========== 8. vehicle ==========
    num = lambda c: pd.to_numeric(ped[c], errors="coerce") if c in ped.columns else pd.Series(np.nan, index=ped.index)
    ped["three wheelers"] = ((num("auto rickshaw") == 1) | (num("rickshaw") == 1)
                             | (num("three wheelers -CNG-") == 1)).astype(int)
    # 'human hauler' is the real [V6]/[A2] column; legacy 'human'/'hauler' are always empty.
    vehicle_cols = ["ambulance", "army vehicle", "bicycle", "bus", "car", "garbagevan", "human hauler",
                    "minibus", "minivan", "motorbike", "pickup", "policecar", "scooter", "suv", "taxi",
                    "truck", "van", "wheelbarrow", "three wheelers"]
    masks = [(c, num(c) == 1) for c in vehicle_cols]
    results_df = rates_for_masks(ped, "vehicle_type", masks)
    print(results_df)
    save_csv(results_df, f"{OUT}/vehicle_stats.csv")
    save_bar_chart_pdf(results_df, "vehicle_type", list(PCT_NAMES.values()), f"{OUT}/vehicle_stats.pdf",
                       "Risky Crossing & Red Light Violation Rate by Vehicle", "%")

    # ========== 9. traffic condition ==========
    # Point-biserial (Pearson on a 0/1 outcome), PAIRWISE over each pair's own complete
    # cases, with a city-resampled CI because the rows are clustered.
    rows = []
    for xvar in ["avg_vehicle_total", "avg_road_width"]:
        row = {"index": xvar}
        for yvar in RATE_METRICS:
            sub = ped[["cluster", xvar, yvar]].dropna()
            n, k = len(sub), sub["cluster"].nunique()
            r = None
            if n >= 30 and k >= MIN_CLUSTERS and sub[xvar].std() > 0 and sub[yvar].std() > 0:
                r = float(sub[xvar].corr(sub[yvar]))
            lo, hi = cluster_corr_ci(sub, "cluster", xvar, yvar) if r is not None else (None, None)
            row.update({yvar: r, f"{yvar}_n": n, f"{yvar}_n_clusters": k,
                        f"{yvar}_ci_low": lo, f"{yvar}_ci_high": hi})
        rows.append(row)
    results_df = pd.DataFrame(rows)
    print(results_df)
    save_csv(results_df, f"{OUT}/road_corr.csv")
    save_bar_chart_pdf(results_df, "index", RATE_METRICS, f"{OUT}/road_corr.pdf",
                       "Correlation with Risky Crossing & Red Light Violation", "Pearson r")

    # ========== 10. time of day and weather ==========
    # Grouping keys only are dropped; each rate uses its own valid subset.
    df_filtered = ped.dropna(subset=["weather", "daytime"])
    rows = []
    for weather, daytime in itertools.product(sorted(df_filtered["weather"].unique()),
                                              sorted(df_filtered["daytime"].unique())):
        sub = df_filtered[(df_filtered["weather"] == weather) & (df_filtered["daytime"] == daytime)]
        if sub.empty:
            continue
        row = {"weather": weather, "daytime": daytime}
        row.update(rate_columns(sub, ["run_red_light", "risky_crossing"], "cluster", scale=100.0,
                                names={"run_red_light": "run_red_light_prob",
                                       "risky_crossing": "risky_crossing_prob"}))
        rows.append(row)
    result_df = pd.DataFrame(rows)
    print(result_df)
    save_csv(result_df, f"{OUT}/weather_daytime_stats.csv")
    if not result_df.empty:
        plot_df = result_df.assign(weather_daytime=result_df["weather"] + " / " + result_df["daytime"])
        save_bar_chart_pdf(plot_df, "weather_daytime", ["run_red_light_prob", "risky_crossing_prob"],
                           f"{OUT}/weather_daytime_stats.pdf",
                           "Risky Crossing & Red Light Violation Rate by Weather & Daytime", "%")
    else:
        remove_stale(f"{OUT}/weather_daytime_stats.pdf")

    # ========== 11. continent (each city weighted equally) ==========
    rows = []
    for cont, grp in ped.dropna(subset=["continent"]).groupby("continent"):
        row = {"continent": cont}
        row.update(city_weighted_row(grp, RATE_METRICS, scale=100.0, names=PCT_NAMES))
        rows.append(row)
    results_df = pd.DataFrame(rows)
    print(results_df)
    save_csv(results_df, f"{OUT}/continent_stats.csv")
    save_bar_chart_pdf(results_df, "continent", list(PCT_NAMES.values()), f"{OUT}/continent_stats.pdf",
                       "Risky Crossing & Red Light Violation Rate by Continent (city-weighted)", "%")

    # ---------- video-level frame shared by sections 12-14 ----------
    for col in ["measured_crossing_speed_mps", "measured_crossing_speed_n", "risky_crossing_ratio",
                "risky_crossing_coverage", "run_red_light_ratio", "crosswalk_usage_ratio",
                "crosswalk_prob", "traffic_light_prob", "crossing_time", "crossing_speed"]:
        if col in vid.columns:
            vid[col] = pd.to_numeric(vid[col], errors="coerce")
    # Measured crossing speed only where it rests on enough crossers.
    vid["measured_crossing_speed_gated"] = vid["measured_crossing_speed_mps"].where(
        vid["measured_crossing_speed_n"] >= MIN_SPEED_CROSSERS)

    # ========== 12. continent crosswalk coefficient ==========
    # All videos count, zeros included: dropping zero-usage / zero-presence videos selected
    # on the outcome. The coefficient (usage / presence) is published only where presence
    # is high enough to divide by -- with crosswalk_prob at most 0.18 in this dataset, a
    # ratio of two near-zero numbers is noise.
    # VALIDITY: the detector behind crosswalk_prob / crosswalk_usage_ratio is at chance against
    # JAAD ground truth (ROC-AUC 0.50 on 346 clips; it keys on a class the shipped weights name
    # 'Flexible_delineator_post'). The values are published for continuity but flagged so no
    # consumer reads them as cross-city behaviour. See validation/results/JAAD_REPORT.md.
    rows = []
    for cont, grp in vid.dropna(subset=["continent"]).groupby("continent"):
        row = {"continent": cont}
        row.update(city_weighted_row(grp, ["crosswalk_usage_ratio", "crosswalk_prob"], min_city_n=1))
        row["validity_note"] = CROSSWALK_VALIDITY_NOTE
        prob, usage = row.get("crosswalk_prob"), row.get("crosswalk_usage_ratio")
        row["crosswalk_coeff"] = (usage / prob if prob is not None and usage is not None
                                  and prob >= 0.05 else None)
        rows.append(row)
    continent_stats = pd.DataFrame(rows)
    if not continent_stats.empty:
        continent_stats = continent_stats.sort_values("continent")
    print(continent_stats)
    save_csv(continent_stats, f"{OUT}/crosswalk_coeff.csv")
    save_bar_chart_pdf(continent_stats, "continent", ["crosswalk_usage_ratio", "crosswalk_prob"],
                       f"{OUT}/crosswalk_coeff.pdf",
                       "Crosswalk Usage and Presence by Continent (city-weighted)\n"
                       "Only policy-eligible observations; see per-video metric validity", "ratio")

    # ========== 13. continent speed and decision time ==========
    # avg_crossing_speed is MEASURED ([S1] crossing speed, videos with >= MIN_SPEED_CROSSERS
    # crossers, each city weighted equally). The externally imported city constant is kept
    # separately as imported_crossing_speed; avg_decision_time is the imported crossing_time
    # (PedX has no measurement of that construct). City constants are taken once per city.
    rows = []
    for cont, grp in vid.dropna(subset=["continent"]).groupby("continent"):
        row = {"continent": cont}
        row.update(city_weighted_row(grp, ["measured_crossing_speed_gated"], min_city_n=1,
                                     names={"measured_crossing_speed_gated": "avg_crossing_speed"},
                                     bounds=None))
        per_city = grp.groupby("cluster")[["crossing_time", "crossing_speed"]].first()
        row["avg_decision_time"] = per_city["crossing_time"].mean() if per_city["crossing_time"].notna().any() else None
        row["avg_decision_time_n_clusters"] = int(per_city["crossing_time"].notna().sum())
        row["imported_crossing_speed"] = per_city["crossing_speed"].mean() if per_city["crossing_speed"].notna().any() else None
        row["imported_crossing_speed_n_clusters"] = int(per_city["crossing_speed"].notna().sum())
        row["crossing_speed_source"] = "measured_[S1]"
        row["decision_time_source"] = "imported_city_constant"
        rows.append(row)
    results_df = pd.DataFrame(rows)
    print(results_df)
    save_csv(results_df, f"{OUT}/crossing_stats.csv")
    save_bar_chart_pdf(results_df, "continent", ["avg_crossing_speed", "imported_crossing_speed"],
                       f"{OUT}/crossing_stats.pdf",
                       "Measured vs Imported Crossing Speed by Continent (city-weighted)", "m/s")

    # ========== 14. city-level correlations ==========
    socio = ["population_city", "population_country", "traffic_mortality", "literacy_rate",
             "avg_height", "med_age", "gini", "gmp"]
    detector = ["traffic_light_prob", "crosswalk_prob"]  # included to expose detector confounds
    imported = ["crossing_time", "crossing_speed"]
    city = city_level(vid, ["measured_crossing_speed_gated"] + detector, city_col="cluster",
                      constant_cols=socio + imported)
    city = city.join(pooled_city_rates(ped, vid), on="cluster")
    city["country"] = city["cluster"].map(vid.dropna(subset=["country"]).groupby("cluster")["country"].first())
    labels = {"measured_crossing_speed_gated": "measured_crossing_speed",
              "crossing_time": "ext_crossing_time", "crossing_speed": "ext_crossing_speed"}
    city = city.rename(columns=labels)
    pedx = ["measured_crossing_speed", "risky_crossing_ratio", "run_red_light_ratio"] + detector
    var_list = [v for v in socio + pedx + [labels[c] for c in imported] if v in city.columns]
    corr_df = city_correlations(city, var_list, pedx)
    save_csv(corr_df, f"{OUT}/city_correlations.csv")

    rho_m = pd.DataFrame(np.nan, index=var_list, columns=var_list)
    annot = pd.DataFrame("", index=var_list, columns=var_list)
    for _, r in corr_df.iterrows():
        if r["spearman_rho"] is None or pd.isna(r["spearman_rho"]):
            continue
        star = "*" if pd.notna(r["q_value_bh"]) and r["q_value_bh"] < 0.05 else ""
        for a, b in [(r["var_x"], r["var_y"]), (r["var_y"], r["var_x"])]:
            rho_m.loc[a, b] = r["spearman_rho"]
            n_units = r["n_countries"] if r["unit"] == "country" else r["n_cities"]
            annot.loc[a, b] = f"{r['spearman_rho']:.2f}{star}\nn={int(n_units)}"
    for v in var_list:  # .values is read-only under pandas 3 copy-on-write
        rho_m.loc[v, v] = 1.0
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(rho_m.astype(float), annot=annot, fmt="", cmap="coolwarm", vmin=-1, vmax=1,
                cbar=True, ax=ax, annot_kws={"fontsize": 6})
    ax.set_title(f"City-level Spearman correlations (blank: n < {MIN_CITIES_CORR}; "
                 "two country covariates: one row per country)\n"
                 "* = BH-FDR q < 0.05 across pairs with a PedX metric; "
                 "ext_* = imported city constants, not PedX measurements")
    fig.tight_layout()
    with PdfPages(f"{OUT}/correlation_heatmap.pdf", metadata=PDF_METADATA) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print("PDF saved: correlation_heatmap.pdf")

    # ========== provenance of this aggregation run ==========
    sha, dirty = git_state()
    prov = {
        "generated_utc": utc_now(),
        "git_sha": sha,
        "git_dirty": dirty,
        "n_videos": int(n_videos),
        "n_cities": int(n_cities),
        "n_pedestrians": int(n_pedestrians),
        "analysis_scope": "experimental" if experimental else "validated",
        "validity_policy": "modules.quality.apply_metric_policy; unknown recording dates remain unknown",
        "min_n": MIN_N, "min_clusters": MIN_CLUSTERS,
        "min_speed_crossers": MIN_SPEED_CROSSERS, "min_risky_coverage": MIN_RISKY_COVERAGE,
        "min_city_n": MIN_CITY_N, "min_cities_corr": MIN_CITIES_CORR,
        "pipeline_versions": vid["pipeline_version"].value_counts(dropna=False).to_dict()
        if "pipeline_version" in vid.columns else None,
        "code_versions": vid["code_version"].value_counts(dropna=False).to_dict()
        if "code_version" in vid.columns else None,
    }
    with open(f"{OUT}/provenance.json", "w", encoding="utf-8") as f:
        json.dump({k: (str(v) if isinstance(v, float) and np.isnan(v) else v) for k, v in prov.items()},
                  f, indent=2, default=str)
    print(f"Provenance saved: {OUT}/provenance.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    main()
