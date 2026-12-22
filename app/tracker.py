"""Lightweight centroid tracker for a transparent portfolio MVP."""

import math


class CentroidTracker:
    def __init__(self, max_distance: float = 70, max_missing: int = 8):
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.next_id = 1
        self.tracks = {}

    @staticmethod
    def center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def update(self, detections):
        centers = [self.center(d["bbox"]) for d in detections]
        assigned = set()
        output = []

        for detection, center in zip(detections, centers):
            best_id, best_dist = None, self.max_distance

            # Only nearby tracks of the same class can represent the same object.
            for track_id, track in self.tracks.items():
                if track_id in assigned:
                    continue
                if track["class_name"] != detection["class_name"]:
                    continue
                dist = math.dist(center, track["center"])
                if dist < best_dist:
                    best_id, best_dist = track_id, dist

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1

            assigned.add(best_id)
            self.tracks[best_id] = {
                "center": center, "class_name": detection["class_name"], "missing": 0
            }
            item = dict(detection)
            item["track_id"] = best_id
            output.append(item)

        # Allow a track to survive brief detector gaps before removing it.
        for track_id in list(self.tracks):
            if track_id not in assigned:
                self.tracks[track_id]["missing"] += 1
                if self.tracks[track_id]["missing"] > self.max_missing:
                    del self.tracks[track_id]
        return output
