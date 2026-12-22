import argparse
import glob
import os
import subprocess

import pandas as pd

COLUMNS = ["New_Name", "Original_Title", "URL"]


def _downloaded(city_dir, name):
    pattern = os.path.join(glob.escape(city_dir), glob.escape(name) + ".*")
    return any(not path.endswith((".part", ".ytdl")) for path in glob.glob(pattern))


def download_city(city, video_ids):
    """Download one city's videos. The number in a file name is the position in the list."""
    city_dir = os.path.join("videos", city)
    os.makedirs(city_dir, exist_ok=True)
    mapping_path = os.path.join(city_dir, f"{city}_mapping.csv")
    records = []
    if os.path.exists(mapping_path):
        records = pd.read_csv(mapping_path, encoding="utf-8-sig", dtype=str,
                              keep_default_na=False).to_dict("records")
    known = {record["URL"]: record["New_Name"] for record in records}
    spare = len(video_ids)

    print(f"=== Downloading videos for {city} (4K preferred), total {len(video_ids)} videos ===")
    for number, vid in enumerate(video_ids, 1):
        url = f"https://www.youtube.com/watch?v={vid}"
        name = known.get(url)
        if name is None:
            name = f"{city}{number}"
            # Another video may hold this name from an earlier numbering.
            while name in known.values():
                spare += 1
                name = f"{city}{spare}"
        if _downloaded(city_dir, name):
            print(f"[skip] Skipping {vid} (already exists)")
            continue

        try:
            result = subprocess.run([
                "yt-dlp", "--get-title",
                "-f", "bestvideo[height=2160]/bestvideo",
                "-o", os.path.join(city_dir, f"{name}.%(ext)s"),
                url
            ], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)

            original_title = result.stdout.strip()

            subprocess.run([
                "yt-dlp",
                "-f", "bestvideo[height=2160]/bestvideo",
                "-o", os.path.join(city_dir, f"{name}.%(ext)s"),
                url
            ], check=True)
        except subprocess.CalledProcessError:
            print(f"Failed to download: {url}")
            continue

        known[url] = name
        records = [record for record in records if record["URL"] != url]
        records.append(dict(zip(COLUMNS, [name, original_title, url])))
        pd.DataFrame(records, columns=COLUMNS).to_csv(mapping_path, index=False, encoding="utf-8-sig")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-city", type=str, default='Toronto', help="Start downloading from this city")
    args = parser.parse_args(argv)

    df = pd.read_csv("mapping.csv")

    start_index = 0
    if args.start_city:
        if args.start_city in df['city'].values:
            start_index = df.index[df['city'] == args.start_city][0]
        else:
            print(f"City not found: {args.start_city}, starting from the first city")

    for _, row in df.iloc[start_index:].iterrows():
        video_ids = row['videos'].strip("[]").split(",")
        download_city(row['city'], [v.strip() for v in video_ids if v.strip()])

    print("All downloads completed")


if __name__ == "__main__":
    main()
