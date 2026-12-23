"""Tests for ingest/events.py, with made-up tracks: no video, no database.

Boxes are (t_s, x1, y1, x2, y2), sampled at 5 fps like the indexer. Times use
the indexer's float maths (i * 6 / 30), so the float-error cases are real.
"""

import numpy as np

from vagent.ingest.events import (
    load_zones,
    smallest_zone,
    stable_changes,
    stationary_events,
    track_zone_visits,
    zone_events,
)

STRIDE, FPS = 6, 30  # 30 fps video sampled every 6th frame = 5 fps
WIDTH = 1280         # 2% of this = 25.6 px stationary threshold

# A 200x200 zone, and a small one inside a bigger one (like a parking row in the lot).
SQUARE = {"square": np.array([[0, 0], [200, 0], [200, 200], [0, 200]], np.float32)}
NESTED = {
    "lot": np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000]], np.float32),
    "row": np.array([[100, 100], [300, 100], [300, 300], [100, 300]], np.float32),
}


def t(i: int) -> float:
    return i * STRIDE / FPS


def box_at(i: int, x: float, y: float, w: float = 10, h: float = 30):
    """A box whose bottom-centre (ground point) is at (x, y) at sample i."""
    return (t(i), x - w / 2, y - h, x + w / 2, y)


def kinds(events):
    return [(e.kind, e.zone, round(e.start_s, 1)) for e in events]


# --- zone enter/exit ----------------------------------------------------------

def test_jitter_on_edge_gives_no_event():
    # Inside, outside for 0.4 s (2 samples), back inside: edge wobble, not an exit.
    xs = [190] * 5 + [210] * 2 + [190] * 10
    boxes = [box_at(i, x, 100) for i, x in enumerate(xs)]
    assert zone_events("v", "v:1", boxes, SQUARE) == []


def test_real_crossing_gives_one_event_at_the_start_of_the_change():
    # Outside for 2 s, then inside for 3 s: enter at the first inside sample.
    xs = [300] * 10 + [100] * 15
    boxes = [box_at(i, x, 100) for i, x in enumerate(xs)]
    assert kinds(zone_events("v", "v:1", boxes, SQUARE)) == [("zone_enter", "square", 2.0)]


def test_enter_then_exit():
    xs = [300] * 10 + [100] * 15 + [300] * 10
    boxes = [box_at(i, x, 100) for i, x in enumerate(xs)]
    assert kinds(zone_events("v", "v:1", boxes, SQUARE)) == [
        ("zone_enter", "square", 2.0),
        ("zone_exit", "square", 5.0),
    ]


def test_track_that_starts_and_ends_inside_gives_no_event():
    # A car parked when the clip starts didn't "arrive" at 0 s (D17).
    boxes = [box_at(i, 100, 100) for i in range(30)]
    assert zone_events("v", "v:1", boxes, SQUARE) == []


def test_change_held_exactly_one_second_counts_despite_float_error():
    # Samples 2..7 are 1.0 s apart on paper, but t(7) - t(2) is 0.9999999999999999.
    # (Only some pairs hit this: t(8) - t(3) comes out as exactly 1.0.)
    inside = [False] * 2 + [True] * 6
    assert stable_changes([t(i) for i in range(8)], inside) == [(t(2), True)]


def test_one_second_is_measured_in_time_not_samples():
    # Detector gap: only 2 inside samples, but 1.6 s apart. Enough by time.
    times = [0.0, 0.2, 0.4, 2.0]
    assert stable_changes(times, [False, False, True, True]) == [(0.4, True)]


def test_ground_point_not_box_centre_is_tested():
    # A tall box whose centre (y = 185) is inside the zone but whose feet
    # (y = 230) are below it. Testing the centre would report an enter.
    far = [box_at(i, 100, 300) for i in range(10)]
    centre_in_feet_out = [box_at(10 + i, 100, 230, h=90) for i in range(10)]
    assert zone_events("v", "v:1", far + centre_in_feet_out, SQUARE) == []


# --- zone visits (track_zones) -------------------------------------------------

def spans(rows):
    return [(r.zone, round(r.start_s, 1), round(r.end_s, 1)) for r in rows]


def test_visit_runs_from_enter_to_exit():
    xs = [300] * 10 + [100] * 15 + [300] * 10
    boxes = [box_at(i, x, 100) for i, x in enumerate(xs)]
    assert spans(track_zone_visits("v", "v:1", boxes, SQUARE)) == [("square", 2.0, 5.0)]


def test_track_inside_all_along_is_one_visit_over_the_whole_track():
    # No enter/exit events (test above), but the track was in the zone.
    boxes = [box_at(i, 100, 100) for i in range(20)]
    assert spans(track_zone_visits("v", "v:1", boxes, SQUARE)) == [("square", 0.0, 3.8)]


def test_edge_jitter_makes_no_visit():
    # Outside, 0.4 s just inside the edge, outside again.
    xs = [210] * 5 + [190] * 2 + [210] * 10
    boxes = [box_at(i, x, 100) for i, x in enumerate(xs)]
    assert track_zone_visits("v", "v:1", boxes, SQUARE) == []


def test_overlapping_zones_each_get_a_visit():
    boxes = [box_at(i, 200, 200) for i in range(10)]  # inside row, and so inside lot
    assert sorted(spans(track_zone_visits("v", "v:1", boxes, NESTED))) == [
        ("lot", 0.0, 1.8),
        ("row", 0.0, 1.8),
    ]


# --- stationary ----------------------------------------------------------------

def test_still_for_12_s_gives_one_stationary_event():
    # 1 px jitter for 12 s, then drives off at 10 px per sample.
    boxes = [box_at(i, 500 + i % 2, 500) for i in range(61)]
    boxes += [box_at(61 + k, 500 + 10 * k, 500) for k in range(1, 30)]
    events = stationary_events("v", "v:1", boxes, NESTED, WIDTH)
    assert len(events) == 1
    e = events[0]
    assert e.kind == "stationary" and e.start_s == 0.0
    # Still until 12 s, plus the first 20 px of driving off: moving less than
    # 25.6 px counts as still, so the end can run a couple of samples late.
    assert 12.0 <= e.end_s <= 12.7
    assert e.duration_s == e.end_s - e.start_s


def test_still_for_8_s_gives_nothing():
    boxes = [box_at(i, 500, 500) for i in range(41)]  # 0 to 8 s
    assert stationary_events("v", "v:1", boxes, NESTED, WIDTH) == []


def test_slow_creep_is_not_stationary():
    # 5 px/s: 50 px over 10 s, well over the 25.6 px threshold.
    boxes = [box_at(i, 500 + i, 500) for i in range(100)]
    assert stationary_events("v", "v:1", boxes, NESTED, WIDTH) == []


def test_two_stops_give_two_events():
    still_a = [box_at(i, 500, 500) for i in range(60)]                  # 0-11.8 s
    drive = [box_at(60 + k, 500 + 20 * k, 500) for k in range(1, 11)]  # 10 samples
    still_b = [box_at(71 + i, 700, 500) for i in range(60)]             # 14.2-26 s
    events = stationary_events("v", "v:1", still_a + drive + still_b, NESTED, WIDTH)
    assert len(events) == 2


# --- smallest zone ---------------------------------------------------------------

def test_stationary_gets_the_smallest_zone():
    boxes = [box_at(i, 200, 200) for i in range(60)]  # inside both row and lot
    [e] = stationary_events("v", "v:1", boxes, NESTED, WIDTH)
    assert e.zone == "row"


def test_smallest_zone_outside_everything_is_none():
    assert smallest_zone((5000, 5000), NESTED) is None
    assert smallest_zone((500, 500), NESTED) == "lot"


def test_real_zones_file_loads():
    # configs/zones/virat_0002.yaml: a parked car in row d is in row d, not just the lot.
    zones = load_zones("VIRAT_S_000200_00_000100_000171")
    assert "parking_row_d" in zones and "parking_lot" in zones
    assert smallest_zone((970, 470), zones) == "parking_row_d"
