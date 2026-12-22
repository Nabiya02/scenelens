"""Command-line entry point."""

import argparse
import json
from pathlib import Path

from google.genai import errors

from app.pipeline import analyze_video
from app.database import connect, save_event
from app.ai_agent import summarize_video


def main():
    parser = argparse.ArgumentParser(description="Analyze driving video with computer vision.")
    parser.add_argument("video")
    parser.add_argument("--output", default="data/output/annotated.mp4")
    parser.add_argument("--frame-interval", type=int, default=3)
    parser.add_argument("--confidence", type=float, default=0.35)
    args = parser.parse_args()

    # Keep the output location ready even when this is the first analysis run.
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    result = analyze_video(args.video, args.output, args.frame_interval, args.confidence)

    conn = connect()

    # Flatten the per-frame events into individual rows for SQLite review.
    for frame in result["frames"]:
        for event in frame["events"]:
            save_event(conn, Path(args.video).name, frame["frame_number"],
                       frame["timestamp_seconds"], event)

    try:
        summary = summarize_video(result["frames"])
    except (errors.APIError, RuntimeError) as error:
        parser.error(f"Could not generate video summary: {error}")

    print(json.dumps({k: v for k, v in result.items() if k != "frames"}, indent=2))
    print("\nVideo summary:")
    print(summary)
    print(f"Saved events to SQLite. Annotated video: {args.output}")

if __name__ == "__main__":
    main()
