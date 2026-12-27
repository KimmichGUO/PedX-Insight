"""mapping.csv: each video second belongs to one place, and gmp is a city figure."""

import json
import os
import re
import sys
from collections import defaultdict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from modules.mapping_utils import _videos_list, normalise_city

MAPPING = pd.read_csv(os.path.join(ROOT, "mapping.csv"), dtype=str, keep_default_na=False, encoding="utf-8")
OPEN_QUESTIONS = os.path.join(ROOT, "docs", "mapping_open_questions_2026-12.csv")
LARGEST_CITY_GMP = 2500  # US$ bn. New York, the largest value, has 2163.


def test_video_ids_are_valid_and_listed_once_per_row():
    for row in MAPPING.itertuples():
        videos = _videos_list(row.videos)
        assert len(videos) == len(set(videos)), (row.id, row.city)
        assert all(re.fullmatch(r"[\w-]{11}", video) for video in videos), (row.id, row.city)


def test_each_place_has_one_row():
    places = MAPPING.assign(city=MAPPING["city"].map(normalise_city))
    named = places[places["city"] != ""]  # names without Latin letters normalise to nothing
    assert not named.duplicated(["city", "state", "country"]).any()


def test_segment_lists_have_equal_length():
    for row in MAPPING.itertuples():
        for video, *lists in zip(_videos_list(row.videos), json.loads(row.time_of_day), json.loads(row.start_time),
                                 json.loads(row.end_time), strict=True):
            assert len({len(values) for values in lists}) == 1, (row.id, row.city, video)
            assert all(start < end for start, end in zip(*lists[1:], strict=True)), (row.id, row.city, video)


def test_no_two_rows_claim_the_same_seconds():
    segments = defaultdict(list)
    for row in MAPPING.itertuples():
        for video, starts, ends in zip(_videos_list(row.videos), json.loads(row.start_time), json.loads(row.end_time),
                                       strict=True):
            segments[video] += [(start, end, row.id) for start, end in zip(starts, ends, strict=True)]
    conflicts = set()
    for video, spans in segments.items():
        for i, (start, end, row_id) in enumerate(spans):
            if any(other != row_id and min(end, e) - max(start, s) > 1 for s, e, other in spans[i + 1:]):
                conflicts.add(video)
    known = set(pd.read_csv(OPEN_QUESTIONS, encoding="utf-8")["video"])
    assert conflicts <= known, f"new conflicts: {sorted(conflicts - known)}"
    assert known <= conflicts, f"resolved, remove from the open questions: {sorted(known - conflicts)}"


def test_gmp_is_not_a_national_figure():
    gmp = pd.to_numeric(MAPPING["gmp"], errors="coerce")
    assert MAPPING.loc[gmp > LARGEST_CITY_GMP, ["id", "city", "gmp"]].empty


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
