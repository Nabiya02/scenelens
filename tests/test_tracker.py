from app.tracker import CentroidTracker


def test_tracker_assigns_id_and_reuses_for_nearby_object():
    # Both detections describe the same car, just slightly shifted.
    tracker = CentroidTracker(max_distance=100)
    first = tracker.update([{"class_name": "car", "bbox": [0, 0, 20, 20], "confidence": .9}])
    second = tracker.update([{"class_name": "car", "bbox": [5, 0, 25, 20], "confidence": .9}])
    assert first[0]["track_id"] == second[0]["track_id"]
