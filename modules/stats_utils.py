"""Shared statistics helpers for the aggregation/stats scripts.

The pedestrian-level rows in `summary_data/all_pedestrian_info.csv` are NOT independent:
pedestrians are nested in videos, and videos in cities (one camera, one detector run, one
street, one culture). Treating them as i.i.d. understates every uncertainty and lets a
single busy video dominate a group rate -- Manila alone contributes 358 of the 1371 rows.

The helpers here make the clustering explicit:

  * `rate_with_ci`      -- a pooled rate or mean with a cluster-robust t interval (cities
                           are the clusters), plus its n and number of clusters, blanked
                           below a minimum support.
  * `cluster_corr_ci`   -- a cluster-bootstrap CI for Pearson r (resample whole cities;
                           Field & Welsh 2007).
  * `bh_fdr`            -- Benjamini-Hochberg q-values (statsmodels).
  * `city_level`        -- collapse video rows to one row per city before any city-level
                           correlation, so a city with three videos is not counted thrice
                           against socio-economic covariates that are constant within it.

The bootstrap is seeded so the published tables are reproducible run-to-run.
"""

import numpy as np
import pandas as pd
from scipy import stats

# Minimum support before a rate is published. A rate below this is written as blank (the
# Visualizer importer skips blank cells) with its n still shown, so a thin cell is visible
# rather than plotted as a confident percentage.
MIN_N = 10
MIN_CLUSTERS = 2
# Fewer clusters than this and a clustered CI is not meaningful; the CI is left blank.
MIN_CLUSTERS_FOR_CI = 5
N_BOOT = 2000
SEED = 20261009


def _as_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def rate_with_ci(values, clusters, *, scale=1.0, bounds=(0.0, 1.0), alpha=0.05,
                 min_n=MIN_N, min_clusters=MIN_CLUSTERS,
                 min_clusters_for_ci=MIN_CLUSTERS_FOR_CI):
    """Pooled mean of a 0/1 (or numeric) series with a cluster-robust t interval.

    The mean is a ratio estimator (sum of values / number of observations). Its variance is
    linearised over clusters, and the quantile is t with k-1 degrees of freedom. A percentile
    cluster bootstrap undercovers with few clusters (about 0.83 for 5), so it is not used here.

    `bounds` is the range of a rate or proportion. The interval is clipped to it, and it is
    blank when the estimate lies on a bound (0 or 100 percent), because the between-cluster
    variance is not estimable there. Pass `bounds=None` for an unbounded quantity.

    Returns a dict: estimate, ci_low, ci_high, n, n_clusters. NA observations are dropped
    (an undetermined observation is not a 0). `scale=100` reports percentages.
    """
    v = _as_numeric(pd.Series(values)).reset_index(drop=True)
    c = pd.Series(clusters).reset_index(drop=True)
    keep = v.notna() & c.notna()
    v, c = v[keep], c[keep]
    n, k = int(len(v)), int(c.nunique())
    out = {"estimate": None, "ci_low": None, "ci_high": None, "n": n, "n_clusters": k}
    if n < min_n or k < min_clusters:
        return out
    mean = float(v.mean())
    out["estimate"] = mean * scale
    if k < min_clusters_for_ci or (bounds is not None and mean in bounds):
        return out
    g = pd.DataFrame({"v": v.to_numpy(float), "c": c.to_numpy()}).groupby("c")["v"].agg(["sum", "count"])
    residual = g["sum"].to_numpy(float) - mean * g["count"].to_numpy(float)
    half = stats.t.ppf(1 - alpha / 2, k - 1) * np.sqrt(k / (k - 1) * np.sum(residual ** 2)) / n
    lo, hi = mean - half, mean + half
    if bounds is not None:
        lo, hi = np.clip([lo, hi], *bounds)
    out["ci_low"], out["ci_high"] = float(lo) * scale, float(hi) * scale
    return out


def rate_columns(frame, metrics, cluster_col, *, scale=1.0, names=None, **kw):
    """One output row's worth of columns for several metrics over `frame`.

    For each metric m (published as names[m] if given) emits m, m_n, m_n_clusters,
    m_ci_low, m_ci_high. The bare metric column keeps the name downstream importers key on.
    """
    names = names or {}
    row = {}
    for m in metrics:
        col = names.get(m, m)
        r = rate_with_ci(frame[m], frame[cluster_col], scale=scale, **kw)
        row[col] = r["estimate"]
        row[f"{col}_n"] = r["n"]
        row[f"{col}_n_clusters"] = r["n_clusters"]
        row[f"{col}_ci_low"] = r["ci_low"]
        row[f"{col}_ci_high"] = r["ci_high"]
    return row


def cluster_corr_ci(frame, cluster_col, x, y, *, n_boot=N_BOOT, seed=SEED, alpha=0.05,
                    min_clusters_for_ci=MIN_CLUSTERS_FOR_CI):
    """Percentile CI for Pearson r of x and y by resampling whole clusters with replacement.

    Each replicate is computed from per-cluster sums. Replicates in which x or y is constant
    are dropped. x and y must be complete.
    """
    frame = frame.dropna(subset=[cluster_col])
    code, clusters = pd.factorize(frame[cluster_col])
    k = len(clusters)
    if k < min_clusters_for_ci:
        return None, None
    a, b = (frame[c].to_numpy(float) - frame[c].mean() for c in (x, y))
    sums = np.stack([np.bincount(code, v, minlength=k)
                     for v in (np.ones(len(a)), a, b, a * a, b * b, a * b)], axis=1)
    pick = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    n, sa, sb, saa, sbb, sab = sums[pick].sum(axis=1).T
    va, vb = saa - sa * sa / n, sbb - sb * sb / n
    ok = (va > 1e-9 * saa) & (vb > 1e-9 * sbb)
    if ok.sum() < n_boot // 2:
        return None, None
    r = (sab - sa * sb / n)[ok] / np.sqrt(va[ok] * vb[ok])
    lo, hi = np.quantile(r, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bh_fdr(pvals):
    """Benjamini-Hochberg q-values; NA p-values stay NA and do not count toward m."""
    from statsmodels.stats.multitest import multipletests
    p = pd.Series(pvals, dtype="float64")
    q = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    if ok.any():
        q[ok] = multipletests(p[ok].to_numpy(), method="fdr_bh")[1]
    return q


def city_level(video_df, value_cols, *, city_col="city", constant_cols=()):
    """Collapse video rows to one row per city.

    `value_cols` (per-video measurements) are averaged across a city's videos;
    `constant_cols` (city/country covariates such as gini or population) are taken once.
    `n_videos` records how many videos stand behind each city row.
    """
    df = video_df.copy()
    for col in list(value_cols) + list(constant_cols):
        if col in df.columns:
            df[col] = _as_numeric(df[col])
    agg = {c: "mean" for c in value_cols if c in df.columns}
    agg.update({c: "first" for c in constant_cols if c in df.columns})
    out = df.groupby(city_col).agg(agg)
    out["n_videos"] = df.groupby(city_col).size()
    return out.reset_index()


def city_cluster_id(df, city_col="city", country_col="country"):
    """Add a city cluster, preferring the pipeline's stable filming-location identity.

    fillna BEFORE concatenating: under pandas 3, str + NA is NA, and a NA cluster id
    silently drops the row from every clustered computation. Labels are only a legacy
    fallback: same-name cities within one country must not share a random effect.
    """
    df = df.copy()
    country = df[country_col].fillna("").astype(str) if country_col in df.columns else ""
    df["cluster"] = df[city_col].fillna("").astype(str) + "|" + country
    if "admin1_code" in df:
        admin = df["admin1_code"].fillna("").astype(str).str.strip()
        df.loc[admin.ne(""), "cluster"] += "|" + admin[admin.ne("")]
    # Verified filming city takes precedence over a searched-city identity. Apply in
    # reverse priority so an absent verified id retains the canonical/legacy fallback.
    for column in ("city_id", "verified_city_id"):
        if column in df:
            identity = df[column].fillna("").astype(str).str.strip()
            present = identity.ne("")
            df.loc[present, "cluster"] = "id:" + identity[present]
    return df


AGE_BINS = [0, 18, 30, 45, 65, 200]
AGE_LABELS = ["<18", "18-29", "30-44", "45-64", "65+"]


def age_band(age):
    """Bin a numeric (model-inferred) age into life-stage bands.

    Grouping by the raw integer age produced ~40 one- or two-person 'groups'; inferred ages
    are also only accurate to several years, so bands are the honest resolution.
    """
    return pd.cut(_as_numeric(age), bins=AGE_BINS, labels=AGE_LABELS, right=False)


def drop_conflicting_videos(*frames):
    """Remove every video id listed under more than one city cluster, from all frames.

    Each frame needs the columns `link` and `cluster`. The city of such a video is unknown,
    and keeping both rows would count its pedestrians twice.
    """
    rows = pd.concat([f[["link", "cluster"]] for f in frames], ignore_index=True)
    counts = rows.groupby("link")["cluster"].nunique()
    bad = counts[counts > 1].index
    if len(bad):
        named = "; ".join(f"{link} ({', '.join(sorted(rows.loc[rows['link'] == link, 'cluster'].unique()))})"
                          for link in bad)
        print(f"WARNING: video listed under more than one city, excluded from city statistics: {named}")
    return tuple(f[~f["link"].isin(bad)] for f in frames)
