import os
from pathlib import Path

import pandas as pd

from modules.completeness import publication_issues
from modules.paths import RESULTS_ROOT
from modules.pipeline import file_hash, read_manifest


def _true(value):
    return str(value).strip().lower() in {"true", "1", "1.0"}


def _analyzed_bytes(folder, video_file):
    """True when the completed run analyzed exactly this file."""
    source = ((read_manifest(folder) or {}).get("configuration") or {}).get("source_sha256")
    return bool(source) and source == file_hash(video_file)


def update_video_status(input_csv, output_csv):
    """Set the flags from the run manifests and delete videos that are no longer needed.

    A video is finished when its folder passes the release completeness check. A row
    without a run manifest is unknown, and its flags are kept.
    """
    if not (os.path.exists(input_csv) and os.path.getsize(input_csv) > 0):
        print(f"Mapping CSV missing or empty, nothing to update: {input_csv}")
        return

    df = pd.read_csv(input_csv)

    # Ensure the status columns exist, and force object dtype: an all-empty CSV column is
    # inferred as float64, and pandas 3 removed the silent upcast on setitem.
    for col in ['downloaded', 'finished']:
        if col not in df.columns:
            df[col] = None
        df[col] = df[col].astype('object')

    videos_dir = "videos"
    if os.path.isdir(videos_dir):
        for file in os.listdir(videos_dir):
            if file.endswith(".mp4.part"):
                file_path = os.path.join(videos_dir, file)
                os.remove(file_path)
                print(f"Deleted unfinished download: {file_path}")

    for idx, row in df.iterrows():
        # Use 'name' (not 'city') to match run.py's f"{name}_{video_id}" folder/file naming.
        video_name = f"{row['name']}_{row['video']}"
        folder = os.path.join(RESULTS_ROOT, video_name)
        video_file = os.path.join(videos_dir, f"{video_name}.mp4")
        exists = os.path.exists(video_file)
        if exists:
            df.at[idx, "downloaded"] = True
        if read_manifest(folder) is None:
            continue
        complete = not publication_issues(Path(folder), allow_legacy=False)
        df.at[idx, "finished"] = complete
        # run.py keeps the video while a requested localization is missing.
        location_pending = (_true(row.get("localization_requested"))
                            and str(row.get("localization_status")).strip().lower() != "ok")
        if complete and exists and not location_pending and _analyzed_bytes(folder, video_file):
            os.remove(video_file)
            df.at[idx, "downloaded"] = False
            print(f"Deleted analyzed video: {video_file}")

    df.to_csv(output_csv, index=False)
    print(f"Result saved to {output_csv}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Refresh downloaded/finished flags in the mapping CSV from the run manifests and videos/."
    )
    parser.add_argument("--input_csv", type=str, default="mapping_one_each.csv",
                        help="Path to the mapping CSV to read.")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Where to write the updated CSV (defaults to overwriting input_csv).")
    args = parser.parse_args()

    update_video_status(args.input_csv, args.output_csv or args.input_csv)
