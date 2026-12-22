from app.event_detector import detect_proximity_events


def test_proximity_event_is_flagged():
    # This setup places the two boxes close enough to trigger review.
    objects = [
        {"class_name": "car", "track_id": 1, "bbox": [0, 0, 40, 40], "confidence": .9},
        {"class_name": "person", "track_id": 2, "bbox": [45, 0, 75, 50], "confidence": .8},
    ]
    events = detect_proximity_events(objects, threshold_px=100)
    assert len(events) == 1
    assert events[0]["requires_review"] is True
