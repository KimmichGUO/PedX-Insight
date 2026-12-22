"""Regression tests for the aggregation, statistics and JAAD scoring fixes."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from modules.completeness import REQUIRED_OUTPUTS
from validation.jaad import report as R
from validation.jaad import score as S


def _validated(records):
    """Mark synthetic rows as eligible so that the metric policy keeps them."""
    for record in records:
        record["eligible_for_comparison"] = True
        record["metric_validity"] = json.dumps({key: {"status": "validated"} for key in record})
    return pd.DataFrame(records)


# ------------------------------------------------------------------ aggregators

def _tree(root, folders, mapping, times=None):
    for name, a1 in folders.items():
        folder = root / "analysis_results" / name
        folder.mkdir(parents=True)
        for required in REQUIRED_OUTPUTS:
            (folder / required).write_text("x\n")
        pd.DataFrame({"metric": list(a1), "value": list(a1.values())}).to_csv(folder / "[A1]video_info.csv", index=False)
        pd.DataFrame({"track_id": [1, 2], "vest": [1, None], "backpack": [0, None],
                      "run_red_light": [1, None]}).to_csv(folder / "[A2]pedestrian_info.csv", index=False)
    pd.DataFrame(mapping).to_csv(root / "mapping.csv", index=False, encoding="utf-8")
    if times is not None:
        pd.DataFrame({"city": list(times), "time": list(times.values())}).to_csv(root / "crossing_time.csv", index=False)
        pd.DataFrame({"city": list(times), "speed": list(times.values())}).to_csv(root / "crossing_speed.csv", index=False)


MAPPING = {"city": ["Chicago", "London", "London", "Berlin"], "state": ["IL", None, "ON", None],
           "country": ["United States", "United Kingdom", "Canada", "Germany"],
           "videos": ["[chi]", "[uk]", "[ca]", "[ber]"]}


def test_imported_constants_join_on_city_and_state(tmp_path, monkeypatch):
    import get_all_video_info
    a1 = {"run_red_light_coverage": 0.5, "hesitation_n": 3, "look_before_cross_n": 4}
    _tree(tmp_path, {"Chicago_chi": a1, "London_unknown": a1, "London_uk": a1, "London_ca": a1,
                     "Berlin_ber": a1}, MAPPING,
          times={"Chicago, IL": 3.8, "London": 3.0, "Berlin": 8.0})
    monkeypatch.chdir(tmp_path)
    get_all_video_info.main(results_root="analysis_results", output_root="out")
    out = pd.read_csv("out/all_video_info.csv").set_index("link")
    assert out.loc["chi", "crossing_time"] == out.loc["chi", "crossing_speed"] == 3.8
    assert out.loc["ber", "crossing_time"] == 8.0
    assert out.loc["uk", "crossing_time"] == 3.0             # the bare name is the row without a state
    assert out.loc[["ca", "unknown"], "crossing_time"].isna().all()
    assert (out["run_red_light_coverage"] == 0.5).all()
    assert (out["hesitation_n"] == 3).all() and (out["look_before_cross_n"] == 4).all()


def test_nullable_detector_flags_stay_integral(tmp_path, monkeypatch):
    import get_all_pede_info
    _tree(tmp_path, {"Berlin_ber": {}}, MAPPING)
    monkeypatch.chdir(tmp_path)
    get_all_pede_info.main(results_root="analysis_results", output_root="out")
    out = pd.read_csv("out/all_pedestrian_info.csv", dtype=str, keep_default_na=False)
    for column in ("vest", "backpack", "run_red_light"):
        assert set(out[column]) <= {"0", "1", ""}, (column, out[column].tolist())


@pytest.mark.parametrize("module", ["get_all_video_info", "get_all_pede_info"])
def test_row_order_does_not_depend_on_the_file_system(tmp_path, monkeypatch, module):
    _tree(tmp_path, {"Berlin_a": {}, "Berlin_b": {}, "Berlin_c": {}}, MAPPING)
    monkeypatch.chdir(tmp_path)
    original = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(sorted(original(self), reverse=True)))
    __import__(module).main(results_root="analysis_results", output_root="out")
    out = pd.read_csv("out/all_pedestrian_info.csv" if module == "get_all_pede_info" else "out/all_video_info.csv")
    assert out["link"].tolist() == sorted(out["link"])


@pytest.mark.parametrize("script", ["get_all_video_info.py", "get_all_pede_info.py", "get_all_video_locations.py"])
def test_redirected_output_survives_a_non_cp1252_city(tmp_path, script):
    _tree(tmp_path, {"Łódź_abc": {}}, {"city": ["Łódź"], "videos": ["[abc]"]})
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(REPO),
           "PEDX_RESULTS_ROOT": "analysis_results"}
    run = subprocess.run([sys.executable, str(REPO / script)], cwd=tmp_path, env=env, capture_output=True, check=False)
    assert run.returncode == 0, run.stderr.decode("utf-8", "replace")[-500:]


def test_mapping_one_each_ids_are_video_ids():
    ids = pd.read_csv(REPO / "mapping_one_each.csv", dtype=str)["video"]
    assert ids[~ids.str.fullmatch(r"[\w-]{11}", na=False)].tolist() == []


# ------------------------------------------------------------------ intervals

def test_t_interval_covers_with_five_cities():
    from modules.stats_utils import rate_with_ci
    rng = np.random.default_rng(1)
    truth, runs, hits = 0.3, 1000, 0
    logit = np.log(truth / (1 - truth))
    # Monte-Carlo reference for the population mean of the logit-normal city rates.
    mean = (1 / (1 + np.exp(-(logit + rng.normal(0, 0.8, 1_000_000))))).mean()
    clusters = np.repeat(np.arange(5), 30)
    for _ in range(runs):
        p = 1 / (1 + np.exp(-(logit + rng.normal(0, 0.8, 5))))
        r = rate_with_ci(rng.random(150) < p[clusters], clusters)
        hits += r["ci_low"] is not None and r["ci_low"] <= mean <= r["ci_high"]
    assert hits / runs >= 0.92, hits / runs


def test_interval_is_blank_at_zero_and_one_hundred_percent():
    from modules.stats_utils import rate_with_ci
    clusters = [f"c{i % 6}" for i in range(60)]
    for value in (0, 1):
        r = rate_with_ci([value] * 60, clusters, scale=100.0)
        assert r["estimate"] == 100.0 * value and r["ci_low"] is None and r["ci_high"] is None
    clipped = rate_with_ci([1] * 10 + [0] * 50, clusters[:10] * 6, scale=100.0)
    assert clipped["ci_low"] >= 0


def test_corr_ci_matches_the_row_resampling_bootstrap():
    from modules.stats_utils import cluster_corr_ci
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"cluster": rng.choice(list("abcdefg"), 200), "x": rng.normal(size=200)})
    frame["y"] = frame["x"] * 0.3 + rng.integers(0, 2, 200)
    ids = frame["cluster"].unique()
    parts = dict(tuple(frame.groupby("cluster")))
    draw = np.random.default_rng(7)
    values = [pd.concat([parts[c] for c in draw.choice(ids, size=len(ids))])[["x", "y"]].corr().iloc[0, 1]
              for _ in range(300)]
    expected = np.quantile(values, [0.025, 0.975])
    assert np.allclose(cluster_corr_ci(frame, "cluster", "x", "y", n_boot=300, seed=7), expected, atol=1e-12)


# ------------------------------------------------------------------ descriptive statistics

COUNTRIES = ["US"] * 4 + ["A", "B", "C", "D", "E", "F", "G", "H"]


def _summary(out):
    """12 cities in 9 countries. Pooled red-light rates rise with gmp; video means fall."""
    peds, vids = [], []
    for i, country in enumerate(COUNTRIES):
        level = 0 if country == "US" else i
        for video, events, n in (("a", 0 if i > 5 else 1, 1), ("b", i + 1, 30)):
            name = f"City{i}_{video}{i}"
            vids.append({"city": f"City{i}", "country": country, "continent": "X", "link": f"{video}{i}",
                         "video_name": name, "measured_crossing_speed_mps": 1.2, "measured_crossing_speed_n": 9,
                         "risky_crossing_coverage": 1.0, "run_red_light_ratio": events / n, "risky_crossing_ratio": 0.5,
                         "crosswalk_usage_ratio": 0.0, "crosswalk_prob": 0.0, "traffic_light_prob": 0.5,
                         "crossing_time": 3.0 + i, "crossing_speed": 1.0, "gmp": 100 + i,
                         "population_city": 10 + i, "population_country": 50 + level,
                         "traffic_mortality": [5, 3, 9, 1, 7, 2, 8, 4, 6][max(level - 3, 0)],
                         "literacy_rate": 90, "avg_height": 170, "med_age": 30, "gini": 30 + level})
            for k in range(n):
                ped = {"city": f"City{i}", "country": country, "continent": "X", "link": f"{video}{i}",
                       "city_link": name, "gender": "male", "age": 30, "run_red_light": int(k < events),
                       "risky_crossing": int(k % 2), "avg_vehicle_total": -1 if k == 0 else 1 + k % 5,
                       "avg_road_width": None, "weather": "shine", "daytime": "Day", "phone_using": 0,
                       "vest_dress": int(k == 0)}
                for column in ["short_sleeved_shirt", "long_sleeved_shirt", "short_sleeved_outwear", "long_sleeved_outwear", "short_sleeved_dress", "long_sleeved_dress", "sling_dress", "vest", "sling", "shorts", "trousers", "skirt", "police_car", "arrow_board", "cones", "accident", "crack", "potholes", "backpack", "umbrella", "handbag", "suitcase"]:
                    ped.setdefault(column, 0)
                peds.append(ped)
    _validated(peds).to_csv(out / "all_pedestrian_info.csv", index=False)
    _validated(vids).to_csv(out / "all_video_info.csv", index=False)
    pd.DataFrame({"duration_seconds": [60, 90], "analysis_seconds": [30, 40]}).to_csv(out / "all_time_info.csv", index=False)


@pytest.fixture(scope="module")
def summary(tmp_path_factory):
    import statistics_with_pdf_save as sw
    out = tmp_path_factory.mktemp("summary")
    _summary(out)
    original, sw.OUT = sw.OUT, str(out)
    try:
        sw.main()
    finally:
        sw.OUT = original
    return out


def _pair(summary, a, b):
    corr = pd.read_csv(summary / "city_correlations.csv")
    return corr[((corr["var_x"] == a) & (corr["var_y"] == b))].iloc[0]


def _pooled(summary):
    """(population_country, pooled red-light rate) with one value per city."""
    vid = pd.read_csv(summary / "all_video_info.csv").groupby("city")["population_country"].first()
    ped = pd.read_csv(summary / "all_pedestrian_info.csv").groupby("city")["run_red_light"].mean()
    return vid, ped.reindex(vid.index)


def test_city_rates_are_pooled_from_pedestrians(summary):
    # Events per city are i+1 or i+2 of 31, so the pooled rate rises with gmp.
    assert _pair(summary, "gmp", "run_red_light_ratio")["spearman_rho"] > 0.95


def test_country_covariates_use_one_row_per_country(summary):
    row = _pair(summary, "population_country", "gini")
    assert row["unit"] == "country" and row["n_countries"] == 9 and row["spearman_rho"] == pytest.approx(1.0)
    mixed = _pair(summary, "population_country", "run_red_light_ratio")
    assert mixed["unit"] == "city" and mixed["n_cities"] == 12 and pd.notna(mixed["p_value"])
    assert mixed["p_value"] != pytest.approx(stats.spearmanr(*_pooled(summary)).pvalue)


def test_fdr_family_holds_only_pairs_with_a_pedx_metric(summary):
    corr = pd.read_csv(summary / "city_correlations.csv")
    pedx = {"measured_crossing_speed", "risky_crossing_ratio", "run_red_light_ratio", "traffic_light_prob",
            "crosswalk_prob"}
    family = corr["var_x"].isin(pedx) | corr["var_y"].isin(pedx)
    assert corr.loc[~family, "p_value"].notna().any() and corr.loc[~family, "q_value_bh"].isna().all()
    assert corr.loc[family & corr["p_value"].notna(), "q_value_bh"].notna().all()


def test_dress_group_includes_vest_and_sling_dresses(summary):
    clothing = pd.read_csv(summary / "clothing_stats.csv").set_index("clothing_type")
    assert clothing.loc["dress", "run_red_light_rate(%)_n"] == 24


def test_empty_road_width_column_gives_an_empty_correlation(summary):
    row = pd.read_csv(summary / "road_corr.csv").set_index("index").loc["avg_road_width"]
    assert row["run_red_light_n"] == 0 and pd.isna(row["run_red_light"])


def test_skipped_figures_remove_the_old_pdf(tmp_path):
    import statistics_inferential as si
    import statistics_with_pdf_save as sw
    for skip in (lambda path: sw.save_bar_chart_pdf(pd.DataFrame(), "gender", ["x"], path),
                 lambda path: si.forest_plot(pd.DataFrame({"estimate": [np.nan]}), path)):
        path = tmp_path / "old.pdf"
        path.write_bytes(b"old")
        skip(str(path))
        assert not path.exists()


# ------------------------------------------------------------------ inferential statistics

def test_video_under_two_cities_is_excluded(tmp_path, monkeypatch, capsys):
    import statistics_inferential as si
    peds = [{"city": city, "country": "X", "link": link, "city_link": f"{city}_{link}", "gender": None,
             "age": None, "run_red_light": 0, "risky_crossing": 0, "crossing_speed_mps": 1.0, "phone_using": 0,
             "nearby_count_beginning": 0, "avg_vehicle_total": -1 if link == "ok" else 4}
            for city, link in (("Tunis", "dup"), ("Ariana", "dup"), ("Ulm", "ok"), ("Ulm", "two")) for _ in range(3)]
    vids = [{"city": city, "country": "X", "link": link, "video_name": f"{city}_{link}",
             "pipeline_version": "dense_v2", "traffic_light_prob": 0.5, "risky_crossing_coverage": 1.0}
            for city, link in (("Tunis", "dup"), ("Ariana", "dup"), ("Ulm", "ok"), ("Ulm", "two"))]
    _validated(peds).to_csv(tmp_path / "all_pedestrian_info.csv", index=False)
    _validated(vids).to_csv(tmp_path / "all_video_info.csv", index=False)
    monkeypatch.setattr(si, "OUT", str(tmp_path))
    d = si.load()
    assert len(d) == 6 and set(d["link"]) == {"ok", "two"}
    assert "dup" in capsys.readouterr().out
    assert d.loc[d["link"] == "ok", "traffic_z"].isna().all()      # -1 means not observed


@pytest.mark.parametrize("empty_cell", [True, False])
def test_separated_model_is_not_estimable(monkeypatch, empty_cell):
    """Under separation a GEE can converge with a huge coefficient and a sandwich SE near 0."""
    import statsmodels.formula.api as smf

    import statistics_inferential as si
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"cluster": np.repeat([f"c{i}" for i in range(12)], 40), "dense": 1.0,
                          "traffic_light_prob": 0.5, "risky_crossing_coverage": 0.7, "speed_ok": np.nan})
    frame["link"] = frame["cluster"]
    frame["phone"] = (rng.random(len(frame)) < 0.15).astype(float)
    events = rng.integers(0, 2, len(frame))
    frame["run_red_light"] = (np.where(frame["phone"] == 1, 0, events) if empty_cell else events).astype(float)
    frame["risky_crossing"] = frame["run_red_light"]
    fitted = SimpleNamespace(converged=True, params=pd.Series({"Intercept": 0.0, "phone": -10705.0}),
                             bse=pd.Series({"Intercept": 0.1, "phone": 2e-15}))
    monkeypatch.setattr(smf, "gee", lambda *a, **kw: SimpleNamespace(fit=lambda **k: fitted))
    monkeypatch.setattr(si, "FAMILIES", {"phone": ("phone", ["phone"], "")})
    out = si.associations(frame)
    rows = out[out["outcome"] == "run_red_light"]
    assert rows["estimate"].isna().all() and rows["p_value"].isna().all()
    assert rows["note"].str.startswith("not estimable").all()


# ------------------------------------------------------------------ JAAD harness

def test_f1_gate_counts_real_positives():
    yt = np.r_[np.ones(18, bool), np.zeros(2, bool)]
    clips = np.arange(20)
    rows = {r["metric"]: r for r in S.binary_rows("t", yt, yt, clips)}
    assert rows["f1"]["n_pos"] == 18 and R.positives(rows["f1"]) == 18
    assert R.judge(rows["f1"], 0.7, min_positives=30) == R.FEW


def test_crosswalk_digest_and_label_follow_the_production_module():
    from validation.jaad.run_pedx import MODE_SRC
    assert "modules/crosswalk/crosswalk_seg.py" in MODE_SRC["crosswalk"]
    m = pd.DataFrame([S.mrow("d_crosswalk_E7_frame", metric, (0.9, 0.8, 0.95), 100, 50, n_pos=60)
                      for metric in ("f1", "recall", "precision")], columns=S.METRIC_COLUMNS)
    names = [v["module"] for v in R.verdicts(m, e7_segmented=True)]
    assert "[E7] crosswalk (segmentation)" in names and not any("class 0" in n for n in names)


def test_empty_red_light_judgement_is_not_false(tmp_path):
    clip = tmp_path / "video_0001"
    clip.mkdir()
    pd.DataFrame({"track_id": [1, 2], "started_frame": [1, 1], "ended_frame": [3, 3], "signal_coverage": [0.0, 1.0],
                  "risk": [None, "risky"]}).to_csv(clip / "[C1]risky_crossing.csv", index=False)
    pd.DataFrame({"track_id": [1, 2], "ran_red_light": [None, True]}).to_csv(clip / "[C5]red_light_runner.csv", index=False)
    gt = {"frames": pd.DataFrame({"clip": "video_0001", "frame": range(3), "traffic_light": "green"})}
    rows, _, d = S.score_signal_coverage(gt, S.Runs(tmp_path), ["video_0001"])
    assert d["ran_red_light"].isna().tolist() == [True, False]
    assert [r["n"] for r in rows if r["metric"] == "C5_ran_red_count"] == [1]
    assert [r["value"] for r in rows if r["metric"] == "C5_excluded_not_judged"] == [1]


def test_empty_looking_values_are_excluded_and_counted(tmp_path):
    clip = tmp_path / "video_0001"
    clip.mkdir()
    pd.DataFrame({"track_id": [1, 2], "n_pose_frames": [5, 5], "looked_left": [None, True],
                  "looked_right": [False, None], "reliable": [True, True]}
                 ).to_csv(clip / "[P12]pose_behavior.csv", index=False)
    pd.DataFrame({"track_id": [1, 2], "crossed": [True, True], "started_frame": [60, 60]}
                 ).to_csv(clip / "[C3]crossing_judge.csv", index=False)
    gt = {"boxes": pd.DataFrame({"clip": "video_0001", "ped_id": ["0_1b", "0_2b"], "frame": [50, 50], "look": [1, 1]}),
          "peds": pd.DataFrame({"clip": "video_0001", "ped_id": ["0_1b", "0_2b"], "crossing_point": [59, 59]})}
    matches = pd.DataFrame({"clip": "video_0001", "gt_id": ["0_1b", "0_2b"], "pred_id": [1, 2]})
    rows, _, d = S.score_looking(gt, S.Runs(tmp_path), ["video_0001"], matches, {"video_0001": 30.0})
    assert d["track_id"].tolist() == [2] and d["pedx_looked"].tolist() == [True]
    assert [r["value"] for r in rows if r["metric"] == "excluded_not_observed"] == [1]


def test_top_vehicles_skip_types_with_no_count(tmp_path):
    import get_all_video_info
    path = tmp_path / "v6.csv"
    pd.DataFrame({"Vehicle_Type": ["car", "bus", "van", "Total"], "Count": [3, 0, 0, 3]}).to_csv(path, index=False)
    assert get_all_video_info.get_top_vehicles(path) == ("car", None, None)


def test_speed_reliable_is_passed_through(tmp_path, monkeypatch):
    import get_all_pede_info
    _tree(tmp_path, {"Berlin_ber": {}}, MAPPING)
    a2 = tmp_path / "analysis_results" / "Berlin_ber" / "[A2]pedestrian_info.csv"
    pd.DataFrame({"track_id": [1, 2], "speed_reliable": [True, None]}).to_csv(a2, index=False)
    monkeypatch.chdir(tmp_path)
    get_all_pede_info.main(results_root="analysis_results", output_root="out")
    out = pd.read_csv("out/all_pedestrian_info.csv", dtype=str, keep_default_na=False)
    assert out["speed_reliable"].tolist() == ["True", ""]


def test_clip_without_a_decodable_sample_is_unscored(tmp_path):
    for clip, labels in (("video_0001", [None, None]), ("video_0002", ["Day", None])):
        (tmp_path / clip).mkdir()
        pd.DataFrame({"frame_id": [0, 30], "daytime_label": labels}).to_csv(tmp_path / clip / "[E6]daytime.csv",
                                                                            index=False)
    gt = {"clips": pd.DataFrame({"clip": ["video_0001", "video_0002"], "day_night": "day",
                                 "time_of_day_raw": "daytime"})}
    _, _, d = S.score_daynight(gt, S.Runs(tmp_path), ["video_0001", "video_0002"])
    assert d["clip"].tolist() == ["video_0002"] and d["day_frac"].tolist() == [1.0]


def _loop_bootstrap(clusters, stat, n_boot=200):
    """Reference implementation: recompute the statistic on the rows of the drawn clips."""
    groups = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    rng = np.random.default_rng(S.SEED)
    values = []
    for _ in range(n_boot):
        value = stat(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
        if np.isfinite(value):
            values.append(value)
    return (stat(np.arange(len(clusters))), *np.percentile(values, [2.5, 97.5]))


def test_vectorised_bootstrap_matches_the_row_loop():
    from validation.jaad import boot as B
    rng = np.random.default_rng(5)
    cl = rng.integers(0, 9, 150)
    yt, yp = rng.random(150) < 0.4, rng.random(150) < 0.5
    score = np.round(rng.random(150) + 0.3 * yt, 1)          # rounded: ties
    other = np.round(score + rng.normal(0, 0.3, 150), 1)
    kw = {"n_boot": 200}
    cases = [
        (B.boot_binary(cl, yt, yp, "f1", **kw), lambda i: S.f1(yt[i], yp[i])),
        (B.boot_binary(cl, yt, yp, "kappa", **kw), lambda i: S.kappa(yt[i], yp[i], labels=[False, True])),
        (B.boot_kappa(cl, yt, yp, [False, True], **kw), lambda i: S.kappa(yt[i], yp[i], labels=[False, True])),
        (B.boot_binary_delta(cl, yt, yp, yt, "recall", **kw), lambda i: S.recall(yt[i], yt[i]) - S.recall(yt[i], yp[i])),
        (B.boot_ratio(cl, score, **kw), lambda i: score[i].mean()),
        (B.boot_auc(cl, yt, score, **kw), lambda i: S.safe_auc(yt[i], score[i])),
        (B.boot_ap(cl, yt, score, **kw), lambda i: S.safe_ap(yt[i], score[i])),
        (B.boot_median(cl, other, **kw), lambda i: float(np.median(other[i]))),
        (B.boot_spearman(cl, score, other, **kw), lambda i: stats.spearmanr(score[i], other[i]).statistic),
    ]
    for number, (fast, stat) in enumerate(cases):
        assert np.allclose(fast, _loop_bootstrap(cl, stat), rtol=0, atol=1e-12), number
