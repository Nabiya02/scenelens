"""Video decoding and sampled-frame iteration."""

import cv2


def iter_video_frames(video_path: str, frame_interval: int = 3):
    if frame_interval < 1:
        raise ValueError("frame_interval must be >= 1")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % frame_interval == 0:
                timestamp = frame_index / fps if fps > 0 else None
                yield frame_index, timestamp, frame
            frame_index += 1
    finally:
        cap.release()

def video_metadata(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    result = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    result["duration_seconds"] = (
        result["frame_count"] / result["fps"] if result["fps"] else None
    )
    return result
