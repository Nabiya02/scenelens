"""Conservative image-space event heuristics; these are review flags, not safety decisions."""

import math


def center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def detect_proximity_events(tracked_objects, threshold_px: float = 100):
    # Compare only vehicles and people; unrelated detections cannot form this event.
    people = [o for o in tracked_objects if o["class_name"] == "person"]
    vehicles = [o for o in tracked_objects if o["class_name"] in
                {"car", "bus", "truck", "motorcycle", "bicycle"}]
    events = []

    for vehicle in vehicles:
        for person in people:
            distance = math.dist(center(vehicle["bbox"]), center(person["bbox"]))
            if distance < threshold_px:
                events.append({
                    "event_type": "potential_proximity",
                    "object_1": f'{vehicle["class_name"]}_{vehicle["track_id"]}',
                    "object_2": f'person_{person["track_id"]}',
                    "distance_pixels": round(distance, 2),
                    "confidence": round(min(vehicle["confidence"], person["confidence"]), 3),
                    "requires_review": True,
                })
    return events
