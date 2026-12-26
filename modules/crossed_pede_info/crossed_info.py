import os

import pandas as pd

from modules.paths import RESULTS_ROOT


def _seen_share_flags(rows, items, threshold=0.2):
    """1 when an item appears in at least `threshold` of the samples that were analysed.

    'None' (read back as NA) when the track has no analysed sample for the item.
    """
    flags = {}
    for item in items:
        share = pd.to_numeric(rows[item], errors='coerce').mean() if item in rows else float('nan')
        flags[item] = 'None' if pd.isna(share) else int(share >= threshold)
    return flags


def extract_pedestrian_info(
    video_path,
    gender_csv_path=None,
    clothing_csv_path=None,
    belongings_csv_path=None,
    crossing_csv_path=None,
    phone_usage_csv_path=None,
    output_csv_path=None,
    risky_crossing_csv=None,
    run_redlight_csv=None,
    crosswalk_usage_csv=None,
    nearby_count_path=None
):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    # Compute output_dir unconditionally so passing output_csv_path while leaving the other
    # csv paths as None does not raise NameError on the default-path derivations below.
    output_dir = os.path.join(RESULTS_ROOT, video_name)
    os.makedirs(output_dir, exist_ok=True)
    if output_csv_path is None:
        output_csv_path = os.path.join(output_dir, "[C7]crossing_pe_info.csv")
    if gender_csv_path is None:
        gender_csv_path = os.path.join(output_dir, "[P6]age_gender.csv")
    if clothing_csv_path is None:
        clothing_csv_path = os.path.join(output_dir, "[P8]clothing.csv")
    if belongings_csv_path is None:
        belongings_csv_path = os.path.join(output_dir, "[P9]pedestrian_belongings.csv")
    if crossing_csv_path is None:
        crossing_csv_path = os.path.join(output_dir, "[C3]crossing_judge.csv")
    if phone_usage_csv_path is None:
        phone_usage_csv_path = os.path.join(output_dir, "[P5]phone_usage.csv")
    if risky_crossing_csv is None:
        risky_crossing_csv = os.path.join(output_dir, "[C1]risky_crossing.csv")
    if run_redlight_csv is None:
        run_redlight_csv = os.path.join(output_dir, "[C5]red_light_runner.csv")
    if crosswalk_usage_csv is None:
        crosswalk_usage_csv = os.path.join(output_dir, "[C4]crosswalk_usage.csv")
    if nearby_count_path is None:
        nearby_count_path = os.path.join(output_dir, "[C10]nearby_count.csv")
    speed_csv_path = os.path.join(output_dir, "[S1]pedestrian_speed.csv")

    def safe_read_csv(path):
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df if not df.empty else pd.DataFrame()
        return pd.DataFrame()

    gender_df = safe_read_csv(gender_csv_path)
    belongings_df = safe_read_csv(belongings_csv_path)
    clothing_df = safe_read_csv(clothing_csv_path)
    crossing_df = safe_read_csv(crossing_csv_path)
    phone_usage_df = safe_read_csv(phone_usage_csv_path)
    risky_crossing_df = safe_read_csv(risky_crossing_csv)
    run_redlight_df = safe_read_csv(run_redlight_csv)
    crosswalk_usage_df = safe_read_csv(crosswalk_usage_csv)
    nearby_count_df = safe_read_csv(nearby_count_path)
    speed_df = safe_read_csv(speed_csv_path)

    belongings_cols = ['backpack', 'umbrella', 'handbag', 'suitcase']
    clothing_cols = ['short_sleeved_shirt', 'long_sleeved_shirt', 'short_sleeved_outwear',
                     'long_sleeved_outwear', 'vest', 'sling', 'shorts', 'trousers',
                     'skirt', 'short_sleeved_dress', 'long_sleeved_dress', 'vest_dress', 'sling_dress']

    output_columns = [
        'track_id', 'crossed', 'nearby_count_beginning', 'nearby_count_whole',
        'risky_crossing', 'run_red_light', 'crosswalk_use_or_not',
        'gender', 'age', 'phone_using',
        'walking_speed_mps', 'crossing_speed_mps', 'decision_delay_s', 'speed_reliable', 'speed_depth_frac',
        *belongings_cols,
        *clothing_cols
    ]

    if crossing_df.empty:
        pd.DataFrame(columns=output_columns).to_csv(output_csv_path, index=False)
        print(f"Crossing CSV empty or missing. Created empty CSV at: {output_csv_path}")
        return

    crossing_df = crossing_df[crossing_df['crossed'] == True]

    output_rows = []
    for _, row in crossing_df.iterrows():
        pid = row['track_id']
        crossed = True

        gender_row = gender_df[gender_df['id'] == pid] if not gender_df.empty else pd.DataFrame()
        gender = gender_row['gender'].values[0] if not gender_row.empty else 'None'
        age = gender_row['age'].values[0] if not gender_row.empty else 'None'

        nearby_row = nearby_count_df[nearby_count_df['track_id'] == pid] if not nearby_count_df.empty else pd.DataFrame()
        nearby_begin = nearby_row['nearby_first_1_5'].values[0] if not nearby_row.empty else 'None'
        nearby_all = nearby_row['nearby_all'].values[0] if not nearby_row.empty else 'None'

        belongings_person = belongings_df[belongings_df['track_id'] == pid] if not belongings_df.empty else pd.DataFrame()
        belongings_result = _seen_share_flags(belongings_person, belongings_cols)

        clothing_person = clothing_df[clothing_df['track_id'] == pid] if not clothing_df.empty else pd.DataFrame()
        clothing_result = _seen_share_flags(clothing_person, clothing_cols)

        phone_person = phone_usage_df[phone_usage_df['track_id'] == pid] if not phone_usage_df.empty else pd.DataFrame()
        if not phone_person.empty:
            phone_ratio = phone_person['phone_using'].astype(str).str.lower().eq("true").sum() / len(phone_person)
            phone_using = 1 if phone_ratio >= 0.1 else 0
        else:
            phone_using = 'None'

        risky = risky_crossing_df[risky_crossing_df['track_id'] == pid] if not risky_crossing_df.empty else pd.DataFrame()
        if not risky.empty:
            # [C1].risk is NA when no signal state was observed during the crossing
            # (see modules/risky_crossing/risky_crossing.py). Such a crossing is
            # UNDETERMINED, not safe -- scoring it 0 here is what fed the degenerate
            # per-gender/per-age rates in statistics_with_pdf_save.py.
            determined = risky[risky['risk'].notna()]
            if determined.empty:
                risky_or_not = 'None'
            else:
                risky_ratio = determined['risk'].astype(str).str.lower().eq("risky").sum() / len(determined)
                risky_or_not = 1 if risky_ratio >= 0.2 else 0
        else:
            risky_or_not = 'None'

        runred_row = run_redlight_df[run_redlight_df['track_id'] == pid] if not run_redlight_df.empty else pd.DataFrame()
        if not runred_row.empty and pd.notna(runred_row['ran_red_light'].values[0]):
            runred = 1 if str(runred_row['ran_red_light'].values[0]).lower() in ["true", "1", "1.0"] else 0
        else:
            runred = 'None'

        cwuse_row = crosswalk_usage_df[crosswalk_usage_df['track_id'] == pid] if not crosswalk_usage_df.empty else pd.DataFrame()
        if not cwuse_row.empty:
            cwuse = 1 if str(cwuse_row['used_crosswalk'].values[0]).lower() in ["true", "1"] else 0
        else:
            cwuse = 'None'

        speed_row = speed_df[speed_df['track_id'] == pid] if not speed_df.empty else pd.DataFrame()

        def _sp(col, speed_row=speed_row):
            return speed_row[col].values[0] if (not speed_row.empty and col in speed_row.columns) else 'None'

        final_row = {
            'track_id': pid,
            'crossed': crossed,
            'nearby_count_beginning': nearby_begin,
            'nearby_count_whole': nearby_all,
            'risky_crossing': risky_or_not,
            'run_red_light': runred,
            'crosswalk_use_or_not': cwuse,
            'gender': gender,
            'age': age,
            'phone_using': phone_using,
            'walking_speed_mps': _sp('walking_speed_mps'),
            'crossing_speed_mps': _sp('crossing_speed_mps'),
            'decision_delay_s': _sp('decision_delay_s'),
            'speed_reliable': _sp('reliable'),
            'speed_depth_frac': _sp('depth_frac'),
            **belongings_result,
            **clothing_result
        }
        output_rows.append(final_row)

    output_df = pd.DataFrame(output_rows, columns=output_columns)
    output_df.to_csv(output_csv_path, index=False)
    print(f"\nPedestrians info results saved to: {output_csv_path}")
