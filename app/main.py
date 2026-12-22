"""Command-line entry point."""

import argparse
import json
import math
from pathlib import Path
import sys

from google.genai import errors

from app.pipeline import analyze_video
from app.database import connect, save_event
from app.ai_agent import summarize_video
from app.video_processor import video_metadata


def main():
    parser = argparse.ArgumentParser(description="Analyze driving video with computer vision.")
    parser.add_argument("video")
    parser.add_argument("--output", default="data/output/annotated.mp4")
    parser.add_argument("--frame-interval", type=int, default=3)
    parser.add_argument("--confidence", type=float, default=0.35)
    args = parser.parse_args()

    if args.frame_interval < 1:
        parser.error("--frame-interval must be at least 1")

    # Keep the output location ready even when this is the first analysis run.
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    try:
        frame_count = video_metadata(args.video)["frame_count"]
    except ValueError as error:
        parser.error(str(error))
    total_sampled_frames = (
        math.ceil(frame_count / args.frame_interval) if frame_count > 0 else None
    )

    def show_progress(completed):
        if not sys.stderr.isatty():
            return

        if total_sampled_frames:
            fraction = min(completed / total_sampled_frames, 1)
            filled = round(30 * fraction)
            bar = "#" * filled + "-" * (30 - filled)
            status = f"Frames [{bar}] {completed}/{total_sampled_frames}"
        else:
            status = f"Frames processed: {completed}"
        print(f"\r{status}", end="", file=sys.stderr, flush=True)

    print("Loading detector and analyzing video...", file=sys.stderr, flush=True)
    result = analyze_video(
        args.video,
        args.output,
        args.frame_interval,
        args.confidence,
        progress_callback=show_progress,
    )
    if sys.stderr.isatty() and result["frames_processed"]:
        print(file=sys.stderr)
    print(
        f"Processed {result['frames_processed']} sampled frames.",
        file=sys.stderr,
        flush=True,
    )

    print("Saving detected events...", file=sys.stderr, flush=True)
    conn = connect()

    # Flatten the per-frame events into individual rows for SQLite review.
    for frame in result["frames"]:
        for event in frame["events"]:
            save_event(conn, Path(args.video).name, frame["frame_number"],
                       frame["timestamp_seconds"], event)

    print("Generating Gemini summary...", file=sys.stderr, flush=True)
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
