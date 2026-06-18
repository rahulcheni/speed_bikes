"""Quick sanity tests for speed_utils.SpeedTracker (no external deps)."""

from speed_utils import SpeedTracker, px_per_s_to_label


def test_basic_speed():
    # 30 fps, bike moves 10 px/frame to the right => 300 px/s
    tracker = SpeedTracker(fps=30, window_frames=5)
    speed = None
    for i in range(6):
        speed = tracker.update(track_id=1, frame_index=i, cx=i * 10, cy=0)
    assert speed is not None
    assert abs(speed - 300) < 1e-6, f"expected ~300 px/s, got {speed}"
    print("test_basic_speed passed:", speed, "px/s")


def test_not_enough_history():
    tracker = SpeedTracker(fps=30, window_frames=5)
    speed = tracker.update(track_id=1, frame_index=0, cx=0, cy=0)
    assert speed is None
    print("test_not_enough_history passed")


def test_window_limits_history_length():
    tracker = SpeedTracker(fps=30, window_frames=3)
    for i in range(10):
        tracker.update(track_id=1, frame_index=i, cx=i * 5, cy=0)
    track = tracker._tracks[1]
    assert len(track.positions) == 3, f"expected window of 3, got {len(track.positions)}"
    print("test_window_limits_history_length passed")


def test_multiple_tracks_independent():
    tracker = SpeedTracker(fps=10, window_frames=4)
    for i in range(5):
        tracker.update(track_id=1, frame_index=i, cx=i * 1, cy=0)   # slow
        tracker.update(track_id=2, frame_index=i, cx=i * 50, cy=0)  # fast
    s1 = tracker.update(track_id=1, frame_index=5, cx=5, cy=0)
    s2 = tracker.update(track_id=2, frame_index=5, cx=250, cy=0)
    assert s2 > s1, "track 2 should be much faster than track 1"
    print("test_multiple_tracks_independent passed:", s1, s2)


def test_stationary_zero_speed():
    tracker = SpeedTracker(fps=30, window_frames=4)
    speed = None
    for i in range(5):
        speed = tracker.update(track_id=1, frame_index=i, cx=100, cy=100)
    assert speed == 0.0
    print("test_stationary_zero_speed passed")


def test_prune_removes_stale_tracks():
    tracker = SpeedTracker(fps=30, window_frames=4)
    tracker.update(track_id=1, frame_index=0, cx=0, cy=0)
    tracker.update(track_id=2, frame_index=0, cx=0, cy=0)
    tracker.prune(active_ids_this_frame={1})
    assert tracker.active_ids() == [1]
    print("test_prune_removes_stale_tracks passed")


def test_label_formatting():
    assert px_per_s_to_label(300) == "300 px/s"
    label = px_per_s_to_label(300, meters_per_pixel=0.05)
    assert label.startswith("~") and "km/h" in label
    print("test_label_formatting passed:", px_per_s_to_label(300), "|", label)


if __name__ == "__main__":
    test_basic_speed()
    test_not_enough_history()
    test_window_limits_history_length()
    test_multiple_tracks_independent()
    test_stationary_zero_speed()
    test_prune_removes_stale_tracks()
    test_label_formatting()
    print("\nAll tests passed.")
