import math
import os

import cv2
import pandas as pd

from modules.paths import RESULTS_ROOT

# Smallest (axis, direction) group used for headway means. At 30 events the standard
# error of a proportion such as platoon_frac is at most 0.09.
MIN_EVENTS_PER_GROUP = 30
# Usable speed steps inside the crossing window needed to count a crosser for the
# hesitation rates: 0.4 s (the minimum state dwell) at the 15 Hz dense rate.
MIN_USABLE_STEPS = 6

def _insight_rollup(output_dir):
    """Roll the per-video novel-insight CSVs up into scalar metrics for [A1].

    The six insight modules and pose write rich per-track/per-event CSVs that previously
    had NO aggregation path — they never reached summary_data or the Globe. Each block is
    independently guarded so a missing/short/legacy file just leaves its metrics absent.
    """
    def _read(name, keep_empty=False):
        p = os.path.join(output_dir, name)
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            return None
        try:
            df = pd.read_csv(p)
        except Exception:
            return None
        return df if keep_empty or not df.empty else None

    def _true(series):
        return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])

    def _reliable(df):
        if "reliable" not in df.columns:
            return df.iloc[0:0]
        return df[_true(df["reliable"])]

    out = {}

    pet = _read("[I1]pet_conflicts.csv")
    if pet is not None and "severity" in pet.columns:
        sev = pet["severity"].astype(str)
        out["pet_severe_conflicts"] = int((sev == "severe").sum())
        out["pet_moderate_conflicts"] = int((sev == "moderate").sum())
        out["pet_queued_interactions"] = int((sev == "queued").sum())
        if "min_pet_s" in pet.columns:
            v = pd.to_numeric(pet["min_pet_s"], errors="coerce").dropna()
            out["pet_min_s"] = round(float(v.min()), 3) if not v.empty else None

    vs = _read("[V8]vehicle_speed.csv")
    if vs is not None and "median_speed_mps" in vs.columns:
        use = _reliable(vs)
        v = pd.to_numeric(use["median_speed_mps"], errors="coerce").dropna()
        v = v[v.map(math.isfinite)]
        if not v.empty:
            out["vehicle_median_speed_mps"] = round(float(v.median()), 3)
            out["vehicle_p85_speed_mps"] = round(float(v.quantile(0.85)), 3)

    hw = _read("[V11]headway_stats.csv")
    if hw is not None and {"lane_half", "n_events"}.issubset(hw.columns):
        # "left"/"right" rows are subsets of "all".
        groups = hw[hw["lane_half"] == "all"]
        n_events = pd.to_numeric(groups["n_events"], errors="coerce")
        for col in ("mean_headway_s", "platoon_frac"):
            if col not in groups.columns:
                continue
            v = pd.to_numeric(groups[col], errors="coerce")
            use = v.notna() & (n_events >= MIN_EVENTS_PER_GROUP)
            if use.any():
                out[col] = round(float((v[use] * n_events[use]).sum() / n_events[use].sum()), 3)
        # Files without "axis" define flow as 60 / mean headway, which is not a count rate.
        if "axis" in groups.columns and "flow_veh_per_min" in groups.columns:
            fl = pd.to_numeric(groups["flow_veh_per_min"], errors="coerce").dropna()
            if not fl.empty:
                out["vehicle_flow_per_min"] = round(float(fl.sum()), 2)

    st = _read("[P10]signal_timing.csv")
    if st is not None and "anticipatory" in st.columns:
        known = st[st["anticipatory"].notna()]
        if not known.empty:
            out["anticipatory_start_frac"] = round(float(
                known["anticipatory"].astype(str).str.lower().isin(["true", "1"]).mean()), 3)
        if "red_exposure_s" in st.columns:
            re_ = pd.to_numeric(st["red_exposure_s"], errors="coerce").dropna()
            if not re_.empty:
                out["mean_red_exposure_s"] = round(float(re_.mean()), 3)

    me = _read("[P11]micro_events.csv")
    if me is not None and "n_midcross_stops" in me.columns:
        if {"crossed", "n_usable_steps"}.issubset(me.columns):
            steps = pd.to_numeric(me["n_usable_steps"], errors="coerce")
            crossers = me[_true(me["crossed"]) & (steps >= MIN_USABLE_STEPS)]
            out["hesitation_n"] = len(crossers)
            for col, name in (("n_midcross_stops", "hesitation_rate"),
                              ("n_aborted_starts", "aborted_start_rate")):
                if len(crossers) and col in crossers.columns:
                    events = pd.to_numeric(crossers[col], errors="coerce").gt(0)
                    out[name] = round(float(events.mean()), 3)
        if "n_evasive_events" in me.columns:
            out["evasive_event_count"] = int(
                pd.to_numeric(me["n_evasive_events"], errors="coerce").fillna(0).sum())

    gr = _read("[I2]pedestrian_groups.csv", keep_empty=True)
    if gr is not None and "group_id" in gr.columns:
        out["n_social_groups"] = int(gr["group_id"].nunique())
        out["grouped_pedestrians"] = int(gr["track_id"].nunique()) if "track_id" in gr.columns else None

    po = _read("[P12]pose_behavior.csv")
    if po is not None:
        use = _reliable(po)
        # Files without n_pre_frames wrote False when nobody was observed before the start.
        if not use.empty and {"looked_left", "looked_right", "n_pre_frames"}.issubset(use.columns):
            seen = use[use["looked_left"].notna() & use["looked_right"].notna()]
            out["look_before_cross_n"] = len(seen)
            if len(seen):
                ll = _true(seen["looked_left"])
                lr = _true(seen["looked_right"])
                out["look_before_cross_frac"] = round(float((ll | lr).mean()), 3)
                out["looked_both_ways_frac"] = round(float((ll & lr).mean()), 3)
        if "cadence_hz" in use.columns:
            c = pd.to_numeric(use["cadence_hz"], errors="coerce").dropna()
            # Archived [P12] files predate the spectral-leakage fix and cannot be
            # regenerated (their source videos are deleted), so ~half their values are
            # band-edge artifacts pinned at 0.50 Hz. Keep only physiologically possible
            # walking cadence (~1.6-2.4 Hz, i.e. about two steps per second).
            c = c[(c >= 1.5) & (c <= 2.6)]
            if not c.empty:
                out["median_cadence_hz"] = round(float(c.median()), 3)
                out["cadence_n"] = int(len(c))

    return out


def generate_video_env_stats(video_path,
                             analysis_interval=1.0,
                             speed_csv_path=None,
                             tracked_pedestrian_csv=None,
                             vehicle_count_csv=None,
                             weather_csv_path=None,
                             sidewalk_csv=None,
                             crosswalk_csv=None,
                             traffic_light_csv=None,
                             road_width_csv=None,
                             road_condition_csv=None,
                             accident_csv_path=None,
                             output_csv_path=None,
                             run_red_csv=None,
                             risky_csv_path=None,
                             traffic_sign_path=None,
                             phone_csv_path=None,
                             age_csv_path=None,
                             crosswalk_usage_csv=None,
                             ):

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(RESULTS_ROOT, video_name)
    os.makedirs(output_dir, exist_ok=True)

    tracked_pedestrian_csv = tracked_pedestrian_csv or os.path.join(output_dir, "[B1]tracked_pedestrians.csv")
    vehicle_count_csv = vehicle_count_csv or os.path.join(output_dir, "[V6]vehicle_count.csv")
    weather_csv_path = weather_csv_path or os.path.join(output_dir, "[E1]weather.csv")
    sidewalk_csv = sidewalk_csv or os.path.join(output_dir, "[E9]sidewalk_detection.csv")
    crosswalk_csv = crosswalk_csv or os.path.join(output_dir, "[E7]crosswalk_detection.csv")
    traffic_light_csv = traffic_light_csv or os.path.join(output_dir, "[E2]traffic_light.csv")
    road_width_csv = road_width_csv or os.path.join(output_dir, "[E5]road_width.csv")
    road_condition_csv = road_condition_csv or os.path.join(output_dir, "[E4]road_condition.csv")
    accident_csv_path = accident_csv_path or os.path.join(output_dir, "[E8]accident_detection.csv")
    run_red_csv = run_red_csv or os.path.join(output_dir, "[C5]red_light_runner.csv")
    risky_csv_path = risky_csv_path or os.path.join(output_dir, "[C1]risky_crossing.csv")
    traffic_sign_path = traffic_sign_path or os.path.join(output_dir, "[E3]traffic_sign.csv")
    phone_csv_path = phone_csv_path or os.path.join(output_dir, "[P5]phone_usage.csv")
    age_csv_path = age_csv_path or os.path.join(output_dir, "[P6]age_gender.csv")
    crosswalk_usage_csv = crosswalk_usage_csv or os.path.join(output_dir, "[C4]crosswalk_usage.csv")
    speed_csv_path = speed_csv_path or os.path.join(output_dir, "[S1]pedestrian_speed.csv")
    output_csv_path = output_csv_path or os.path.join(output_dir, "[A1]video_info.csv")

    # Exposure denominator. run.py deletes the source video after analysis, so a
    # re-run of the summary modes (or any regeneration of [A1]) opens nothing and
    # CAP_PROP_FRAME_COUNT returns 0 -- which is how duration_seconds ended up NULL
    # in 26 of 28 published rows while total_frames read 0. new_track_id_with_imgs.py
    # writes [B0]video_meta.csv at tracking time for exactly this case; consult it
    # rather than emitting blanks. duration_source records which path was taken.
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else None
    cap.release()
    # cv2 returns -1 (not 0) for FRAME_COUNT on a file it cannot open, and run.py has
    # already deleted the video by the time the summary modes run. Normalise the sentinel
    # here so a negative frame count can never be published as data.
    if total_frames is None or total_frames <= 0:
        total_frames = None
    duration_source = "video" if (total_frames and duration) else None

    if not duration or not total_frames:
        meta_path = os.path.join(output_dir, "[B0]video_meta.csv")
        if os.path.exists(meta_path):
            try:
                meta_df = pd.read_csv(meta_path)
                # [B0] is a single wide row: video_name,fps,width,height,total_frames
                if not meta_df.empty:
                    meta = meta_df.iloc[0]
                    meta_frames = pd.to_numeric(meta.get("total_frames"), errors="coerce")
                    meta_fps = pd.to_numeric(meta.get("fps"), errors="coerce")
                    if pd.notna(meta_frames) and meta_frames > 0:
                        total_frames = int(meta_frames)
                        if pd.notna(meta_fps) and meta_fps > 0:
                            duration = float(meta_frames) / float(meta_fps)
                            duration_source = "video_meta"
            except Exception as e:
                print(f"[warn] could not read {meta_path}: {e}")

    if not duration:
        # Last resort: run.py's own record of the download, written before deletion.
        at_path = os.path.join(output_dir, "[A3]analysis_time.csv")
        if os.path.exists(at_path):
            try:
                at_df = pd.read_csv(at_path)
                if not at_df.empty:
                    at_duration = pd.to_numeric(at_df.iloc[0].get("duration_seconds"), errors="coerce")
                    if pd.notna(at_duration) and at_duration > 0:
                        duration = float(at_duration)
                        duration_source = "analysis_time"
            except Exception as e:
                print(f"[warn] could not read {at_path}: {e}")

    # A missing file is None. A header-only file is an empty frame: counts from it are 0.
    def read_csv_if_present(path):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return pd.read_csv(path)
        return None

    def safe_read_csv(path):
        df = read_csv_if_present(path)
        return df if df is not None and not df.empty else None

    tracked_df = read_csv_if_present(tracked_pedestrian_csv)
    vehicle_df = read_csv_if_present(vehicle_count_csv)
    weather_df = safe_read_csv(weather_csv_path)
    sidewalk_df = safe_read_csv(sidewalk_csv)
    crosswalk_df = safe_read_csv(crosswalk_csv)
    traffic_light_df = safe_read_csv(traffic_light_csv)
    road_width_df = safe_read_csv(road_width_csv)
    road_condition_df = safe_read_csv(road_condition_csv)
    accident_df = safe_read_csv(accident_csv_path)
    runred_df = read_csv_if_present(run_red_csv)
    risky_df = safe_read_csv(risky_csv_path)
    traffic_sign_df = safe_read_csv(traffic_sign_path)
    phone_df = safe_read_csv(phone_csv_path)
    age_df = safe_read_csv(age_csv_path)
    crosswalk_usage_df = safe_read_csv(crosswalk_usage_csv)
    speed_df = safe_read_csv(speed_csv_path)

    # Total pedestrians. [B1] holds ~1 row per analysis_interval seconds (NOT per native
    # frame), so the old `fps*0.5` frame count demanded ~15-30 s of continuous same-id
    # presence and severely undercounted. Threshold on the number of SAMPLED rows that
    # corresponds to a minimum visible duration instead.
    min_visible_seconds = 1.5
    interval = analysis_interval if analysis_interval and analysis_interval > 0 else 1.0
    min_rows_threshold = max(1, math.ceil(min_visible_seconds / interval))
    valid_pedestrians = []
    if tracked_df is not None:
        for tid, group in tracked_df.groupby('track_id'):
            if len(group) >= min_rows_threshold:
                valid_pedestrians.append(tid)
    total_pedestrians = len(valid_pedestrians) if tracked_df is not None else None

    # Measured (not imported) mean pedestrian walking speed in m/s, from [S1] — RELIABLE
    # tracks only. No fallback to unreliable tracks: archives analyzed with the old 1 Hz
    # fragmenting tracker retain multi-row tracks mostly for STATIONARY pedestrians (movers
    # fragmented into dropped 1-row tracks), so their "median speed" is a selection artifact
    # (~0.05 m/s). Refuse (None) rather than fabricate; the metric populates on videos
    # analyzed with the dense tracking pass.
    measured_walking_speed = None
    measured_crossing_speed = None
    measured_speed_n = None
    if speed_df is not None and 'walking_speed_mps' in speed_df.columns and not speed_df.empty \
            and 'reliable' in speed_df.columns:
        reliable = speed_df[speed_df['reliable'] == True]
        if not reliable.empty:
            # WALKING speed must describe people who are walking. Most tracks at a signalised
            # corner are pedestrians WAITING (and the camera gate keeps precisely those
            # stopped-at-the-lights intervals), so including them dragged this metric down to
            # 0.3-1.2 m/s. Restrict to tracks actually in motion.
            moving = reliable[reliable['walking_speed_mps'] >= 0.3]
            if not moving.empty:
                val = moving['walking_speed_mps'].median()
                measured_walking_speed = round(float(val), 3) if val == val else None
            # CROSSING speed: the headline behavioural metric, and the like-for-like
            # counterpart of the imported city-constant `crossing_speed`.
            if 'crossing_speed_mps' in reliable.columns:
                cs = pd.to_numeric(reliable['crossing_speed_mps'], errors='coerce').dropna()
                if not cs.empty:
                    measured_crossing_speed = round(float(cs.median()), 3)
                    measured_speed_n = int(len(cs))

    # risky_crossing_ratio is EVIDENCE-POSITIVE as of 2026-09-07: it is computed over
    # the crossings whose signal state was actually observed, NOT over all crossings.
    # See modules/risky_crossing/risky_crossing.py for why. A video where no crossing
    # had an observed signal yields None, not 0.0 and not 1.0.
    #
    # risky_crossing_coverage is the share of crossings that were determinable. It must
    # be published with the ratio and used to gate it -- coverage correlates +0.580
    # (p = 0.003) with traffic_light_prob, so a low-coverage city's ratio rests on a
    # biased subsample, and within the dense_v2 tier the residual confound is still
    # significant (rho -0.650, p = 0.022).
    risky_crossing_ratio = None
    risky_crossing_coverage = None
    unsignalled_crossing_ratio = None
    if risky_df is not None and 'track_id' in risky_df.columns and 'risk' in risky_df.columns:
        per_track = risky_df.drop_duplicates(subset='track_id')
        n_crossed = len(per_track)
        determined = per_track[per_track['risk'].notna()]
        if n_crossed > 0:
            risky_crossing_coverage = round(len(determined) / n_crossed, 4)
        if len(determined) > 0:
            n_risky = (determined['risk'].astype(str).str.lower() == 'risky').sum()
            risky_crossing_ratio = n_risky / len(determined)
        # The pre-2026-09 construct, retained under an honest name so the historical
        # series stays reconstructible. This is an environment-characterisation
        # descriptor dominated by detector recall -- not behaviour.
        if 'unsignalled_ratio' in per_track.columns:
            uns = pd.to_numeric(per_track['unsignalled_ratio'], errors='coerce').dropna()
            if not uns.empty:
                unsignalled_crossing_ratio = round(float(uns.mean()), 4)

    # Like risky_crossing_ratio: computed over the determined crossings only.
    runred_ratio = None
    runred_coverage = None
    if runred_df is not None and 'track_id' in runred_df.columns and 'ran_red_light' in runred_df.columns:
        per_track = runred_df.drop_duplicates(subset='track_id')
        determined = per_track[per_track['ran_red_light'].notna()]
        # Files without light_coverage wrote False for undeterminable crossings.
        if len(per_track) > 0 and 'light_coverage' in per_track.columns:
            runred_coverage = round(len(determined) / len(per_track), 4)
        if len(determined) > 0:
            ran = determined['ran_red_light'].astype(str).str.lower().isin(['true', '1', '1.0'])
            runred_ratio = float(ran.mean())

    if vehicle_df is not None:
        # Exclude the producer's 'Total' summary row (written with a capital 'T' by
        # count_vehicle.py); a case-sensitive '!= "total"' filter would leave it in and
        # both double-count total_vehicles and let 'Total' lead top3_vehicles.
        non_total_df = vehicle_df[vehicle_df['Vehicle_Type'].str.lower() != 'total']
        total_vehicles = int(non_total_df['Count'].sum())
        seen_df = non_total_df[non_total_df['Count'] > 0]
        top3_vehicles = seen_df.sort_values(by='Count', ascending=False).head(3)['Vehicle_Type'].tolist()
    else:
        total_vehicles = None
        top3_vehicles = None

    main_weather = weather_df['weather_label'].mode().iloc[0] if weather_df is not None and 'weather_label' in weather_df.columns else None

    # Each source CSV is divided by its own row count, not total_frames: some producers
    # write one row per analyzed (every-Nth) frame (traffic_light, traffic_sign, accident,
    # sidewalk) while others write one row per frame. Using len(df) yields the correct
    # fraction in both cases and avoids a divide-by-zero when the video is unreadable
    # (safe_read_csv already returns None for empty inputs, so len(df) >= 1 here).
    # Count only rows with a real, non-empty polygons string. astype(str) alone would
    # turn NaN (empty cell = no sidewalk that frame) into the truthy string 'nan' and
    # pin sidewalk_prob at ~1.0 regardless of content; require .notna() first
    # (mirroring env_info.py's handling of the same column).
    sidewalk_prob = None
    if sidewalk_df is not None and 'polygons' in sidewalk_df.columns:
        sidewalk_prob = (sidewalk_df['polygons'].notna() &
                         (sidewalk_df['polygons'].astype(str).str.strip() != "")).sum() / len(sidewalk_df)

    crosswalk_prob = (crosswalk_df['crosswalk_detected'].str.lower() == "yes").sum() / len(crosswalk_df) if crosswalk_df is not None else None

    traffic_light_prob = None
    if traffic_light_df is not None and 'main_light_color' in traffic_light_df.columns:
        colors = ['yellow', 'red', 'green']
        traffic_light_frames = traffic_light_df['main_light_color'].isin(colors).sum()
        traffic_light_prob = traffic_light_frames / len(traffic_light_df)

    avg_road_width = road_width_df['Road Width (m)'].mean() if road_width_df is not None and 'Road Width (m)' in road_width_df.columns else None

    crack_prob = None
    pothole_prob = None
    if road_condition_df is not None:
        # A blank row was not analysed and does not count as "no damage".
        crack_cols = ['Longitudinal Crack', 'Transverse Crack', 'Alligator Crack']
        if set(crack_cols).issubset(road_condition_df.columns):
            cracks = road_condition_df[crack_cols].dropna(how='all')
            crack_prob = (cracks.sum(axis=1) > 0).mean() if len(cracks) else None
        if road_condition_df.get('Potholes', pd.Series(dtype=float)).notna().any():
            pothole_prob = road_condition_df['Potholes'].mean()

    accident_probs = {}
    for cls in ['police_car', 'Arrow Board', 'cones', 'accident']:
        if accident_df is not None and cls in accident_df.columns:
            accident_probs[cls] = accident_df[cls].sum() / len(accident_df)
        else:
            accident_probs[cls] = None

    total_traffic_signs = None
    signs_rate = None
    if traffic_sign_df is not None and 'sign_classes_1' in traffic_sign_df.columns and 'sign_classes_2' in traffic_sign_df.columns:
        count_1 = traffic_sign_df['sign_classes_1'].fillna('').apply(lambda x: len([s for s in str(x).split(';') if s.strip() != ''])).sum()
        count_2 = traffic_sign_df['sign_classes_2'].fillna('').apply(lambda x: len([s for s in str(x).split(';') if s.strip() != ''])).sum()
        total_traffic_signs = int(count_1 + count_2)
        signs_rate = total_traffic_signs / len(traffic_sign_df)

    total_crossed_pedestrians = runred_df['track_id'].nunique() if runred_df is not None and 'track_id' in runred_df.columns else None

    phone_usage_ratio = None
    if phone_df is not None and 'phone_using' in phone_df.columns:
        phone_summary = phone_df.groupby('track_id')['phone_using'].mean()
        phone_using_true_count = (phone_summary > 0.1).sum()
        total_track_ids = phone_summary.shape[0]
        phone_usage_ratio = phone_using_true_count / total_track_ids if total_track_ids > 0 else None

    crosswalk_ratio = None
    if crosswalk_usage_df is not None and 'used_crosswalk' in crosswalk_usage_df.columns:
        crosswalk_ratio = (crosswalk_usage_df['used_crosswalk'] == True).sum() / len(crosswalk_usage_df) if len(crosswalk_usage_df) > 0 else None

    age_mode = None
    if age_df is not None and 'age' in age_df.columns:
        age_mode = age_df['age'].mode().iloc[0] if not age_df['age'].mode().empty else None


    data = [
        ["video_name", video_name],
        ["duration_seconds", duration],
        ["duration_source", duration_source],
        ["total_frames", total_frames],
        ["total_pedestrians", total_pedestrians],
        ["total_crossed_pedestrians", total_crossed_pedestrians],
        ["measured_avg_walking_speed_mps", measured_walking_speed],
        ["measured_crossing_speed_mps", measured_crossing_speed],
        ["measured_crossing_speed_n", measured_speed_n],
        # Which pipeline produced this row. total_pedestrians is NOT comparable across
        # versions: the legacy 1 Hz tracker fragmented and under-counted (a stale row-count
        # threshold could even yield 0), while dense_v2 counts every tracked pedestrian.
        # Consumers must group/filter on this rather than averaging the two together.
        ["pipeline_version", "dense_v2" if os.path.exists(
            os.path.join(output_dir, "[B2]dense_tracks.csv")) else "legacy_1hz"],
        ["average_age", age_mode],
        ["phone_usage_ratio", phone_usage_ratio],
        ["risky_crossing_ratio", risky_crossing_ratio],
        ["risky_crossing_coverage", risky_crossing_coverage],
        ["unsignalled_crossing_ratio", unsignalled_crossing_ratio],
        ["run_red_light_ratio", runred_ratio],
        ["run_red_light_coverage", runred_coverage],
        ["crosswalk_usage_ratio", crosswalk_ratio],
        ["traffic_signs_ratio", signs_rate],
        ["total_vehicles", total_vehicles],
        ["top3_vehicles", top3_vehicles],
        ["main_weather", main_weather],
        ["sidewalk_prob", sidewalk_prob],
        ["crosswalk_prob", crosswalk_prob],
        ["traffic_light_prob", traffic_light_prob],
        ["avg_road_width", avg_road_width],
        ["Crack_prob", crack_prob],
        ["Potholes_prob", pothole_prob],
    ]

    for cls, prob in accident_probs.items():
        data.append([f"{cls}_prob", prob])

    # Novel-insight rollup (PET conflicts, vehicle speed, headways, signal timing,
    # hesitation, social groups, pose) — previously stranded on disk with no path to
    # summary_data or the Globe.
    for metric, value in _insight_rollup(output_dir).items():
        data.append([metric, value])

    output_df = pd.DataFrame(data, columns=["metric", "value"])
    output_df.to_csv(output_csv_path, index=False)
    print(f"Video environment stats saved to: {output_csv_path}")
