"""End-to-end video analysis orchestration."""

import time

import cv2

from app.video_processor import iter_video_frames
from app.detector import ObjectDetector
from app.tracker import CentroidTracker
from app.event_detector import detect_proximity_events


def analyze_video(video_path, output_path, frame_interval=3, confidence=0.35,
                  proximity_threshold=100, model_name="yolo11n.pt",
                  progress_callback=None):
    detector = ObjectDetector(model_name=model_name, confidence=confidence)
    tracker = CentroidTracker()
    writer = None
    frame_results = []
    started = time.perf_counter()

    # Tracking and event detection are applied to each sampled frame in sequence.
    for frame_number, timestamp, frame in iter_video_frames(video_path, frame_interval):
        detections = detector.detect(frame)
        tracked = tracker.update(detections)
        events = detect_proximity_events(tracked, proximity_threshold)

        # Labels include an identity as well as the model's confidence for review.
        for obj in tracked:
            x1, y1, x2, y2 = map(int, obj["bbox"])
            label = f'{obj["class_name"]} #{obj["track_id"]} {obj["confidence"]:.2f}'
            cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 80), 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 220, 80), 2)

        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     20.0 / frame_interval, (w, h))
        writer.write(frame)

        frame_results.append({
            "frame_number": frame_number,
            "timestamp_seconds": timestamp,
            "objects": tracked,
            "events": events,
        })
        if progress_callback is not None:
            progress_callback(len(frame_results))

    if writer:
        writer.release()

    elapsed = time.perf_counter() - started
    return {
        "frames_processed": len(frame_results),
        "elapsed_seconds": round(elapsed, 3),
        "processing_fps": round(len(frame_results) / elapsed, 2) if elapsed else 0,
        "frames": frame_results,
        "output_path": output_path,
    }
