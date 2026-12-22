"""Generate a video summary from the detector's structured observations."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


def build_video_observations(frames):
    tracks = {}
    proximity_flags = {}

    for frame in frames:
        frame_number = frame.get("frame_number")
        timestamp = frame.get("timestamp_seconds")

        for obj in frame.get("objects", []):
            key = (obj["class_name"], obj["track_id"])
            track = tracks.setdefault(key, {
                "class_name": obj["class_name"],
                "track_id": obj["track_id"],
                "frames_seen": 0,
                "first_frame": frame_number,
                "last_frame": frame_number,
                "first_timestamp_seconds": timestamp,
                "last_timestamp_seconds": timestamp,
            })
            track["frames_seen"] += 1
            if frame_number is not None:
                first_frame = track["first_frame"]
                last_frame = track["last_frame"]
                track["first_frame"] = (
                    frame_number if first_frame is None else min(first_frame, frame_number)
                )
                track["last_frame"] = (
                    frame_number if last_frame is None else max(last_frame, frame_number)
                )
            if timestamp is not None:
                first_timestamp = track["first_timestamp_seconds"]
                last_timestamp = track["last_timestamp_seconds"]
                track["first_timestamp_seconds"] = (
                    timestamp if first_timestamp is None else min(first_timestamp, timestamp)
                )
                track["last_timestamp_seconds"] = (
                    timestamp if last_timestamp is None else max(last_timestamp, timestamp)
                )

        for event in frame.get("events", []):
            key = (event["object_1"], event["object_2"])
            flag = proximity_flags.setdefault(key, {
                "objects": list(key),
                "frames_flagged": 0,
                "first_timestamp_seconds": timestamp,
                "last_timestamp_seconds": timestamp,
                "closest_center_distance_pixels": event["distance_pixels"],
            })
            flag["frames_flagged"] += 1
            if timestamp is not None:
                first_timestamp = flag["first_timestamp_seconds"]
                last_timestamp = flag["last_timestamp_seconds"]
                flag["first_timestamp_seconds"] = (
                    timestamp if first_timestamp is None else min(first_timestamp, timestamp)
                )
                flag["last_timestamp_seconds"] = (
                    timestamp if last_timestamp is None else max(last_timestamp, timestamp)
                )
            flag["closest_center_distance_pixels"] = min(
                flag["closest_center_distance_pixels"], event["distance_pixels"]
            )

    track_list = sorted(
        tracks.values(),
        key=lambda track: (
            track["first_frame"] is None,
            track["first_frame"] if track["first_frame"] is not None else 0,
        ),
    )
    flag_list = list(proximity_flags.values())

    return {
        "sampled_frame_count": len(frames),
        "detected_track_count": len(track_list),
        "tracks": track_list[:100],
        "tracks_omitted": max(0, len(track_list) - 100),
        "proximity_flag_pair_count": len(flag_list),
        "proximity_flags": flag_list[:100],
        "proximity_flag_pairs_omitted": max(0, len(flag_list) - 100),
    }


def summarize_video(frames):
    observations = build_video_observations(frames)
    if observations["detected_track_count"] == 0:
        return "No supported objects were detected in the sampled video frames."

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY to generate the video summary. "
            "The key is read from the environment and is not stored in the project."
        )

    client = genai.Client(api_key=api_key)
    response = client.interactions.create(
        model=os.getenv("GEMINI_MODEL", "gemini-helium"),
        system_instruction=(
            "Write a concise, plain-language summary of the video based only on "
            "the supplied object detections and proximity flags for a non-technical audience. The data comes "
            "from sampled frames, not a complete visual review. Do not invent "
            "actions, intent, or details not present in the data. Describe "
            "proximity entries as heuristic flags, and never treat pixel "
            "distances as physical distances or as safety conclusions. Mention "
            "when there are no proximity flags."
        ),
        input=json.dumps(observations, separators=(",", ":")),
        store=False,
    )

    summary = response.output_text
    if not summary or not summary.strip():
        raise RuntimeError("The language model returned an empty video summary.")

    return summary.strip()
