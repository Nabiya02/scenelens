# SceneLens - AI-Powered Video Intelligence

SceneLens is an interview/portfolio MVP that processes driving or simulation footage with OpenCV and a pretrained YOLO model, tracks detected objects, flags simple proximity events, persists review items in SQLite, and provides a Streamlit human-review interface.

> **Safety and scope:** This is an educational video analytics prototype, not an autonomous-driving, collision-warning, or safety system. Its proximity heuristic uses 2D image-space bounding-box centers. Pixel distance is not physical distance, and results must not be used to make real-world driving decisions.

## Features

- Sampled video-frame decoding with OpenCV.
- Pretrained YOLO object detection for people, cars, bicycles, motorcycles, buses, and trucks.
- Lightweight centroid tracking with persistent IDs across nearby frames.
- Rule-based potential-proximity flags.
- Annotated MP4 output.
- SQLite event persistence and human review status.
- Streamlit dashboard with processing metrics and review queue.
- Gemini-generated text summaries based on detected objects and proximity flags.
- Unit tests for tracking, event detection, and metric calculations.

## Architecture

```text
Video upload
    |
    v
OpenCV frame sampling
    |
    v
YOLO object detection
    |
    v
Centroid tracking
    |
    v
Proximity event heuristics
    |                    |
    v                    v
SQLite event store   Annotated MP4
    |
    v
Streamlit human-review dashboard
    |
    v
Approved / rejected / uncertain feedback
```

## Setup

Python 3.10–3.12 is recommended.

```bash
git clone <YOUR_REPOSITORY_URL>
cd scenelens
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ultralytics downloads the configured model weights (`yolo11n.pt`) on first use. Model download and inference require network access for the initial setup and compatible hardware/software.

Add your Gemini API key to the `.env` file in the project root. The app loads this file automatically. `.env` is ignored by Git; do not commit or share it. The summary uses `gemini-helium` by default. You can set `GEMINI_MODEL` in `.env` to use another compatible model. Only aggregated detection metadata is sent to Gemini; video frames are not uploaded, and API-side interaction storage is disabled.

## Run the command-line pipeline

```bash
python -m app.main path/to/driving_video.mp4 --output data/output/annotated.mp4
```

The CLI shows sampled-frame progress in the terminal, then reports when it saves events and generates the Gemini summary.

Optional arguments:

```bash
python -m app.main path/to/video.mp4 --frame-interval 2 --confidence 0.4
```

## Run the dashboard

```bash
streamlit run dashboard.py
```

Upload an MP4, MOV, or AVI video. The dashboard processes it, displays an annotated output and summary, and saves flagged events for review.

## Run tests

```bash
pytest -q
```

Tests cover core tracking, proximity event logic, and metric calculations. They do not establish the accuracy of the pretrained detector on a particular dataset.

## Evaluation

`app/evaluator.py` provides precision, recall, and F1 calculation for binary event labels. To conduct a meaningful evaluation, create a manually annotated ground-truth set, define the event-matching rule, and compare predictions to labels. The dashboard's processing FPS is a throughput measurement for sampled frames, not necessarily the source video's real-time FPS. Generated summaries describe detector observations and heuristic flags, not a complete visual review of the video.

## Design decisions and trade-offs

1. **Frame sampling:** processing every Nth frame reduces compute cost but can miss short-lived events.
2. **Pretrained detector:** enables a useful prototype without collecting and training a custom dataset. Domain shift may reduce accuracy on unusual cameras, weather, or simulation assets.
3. **Centroid tracker:** easy to understand and test, but less robust than ByteTrack/DeepSORT under occlusion, crowded scenes, and fast motion.
4. **Image-space proximity:** useful as a review heuristic only. It does not estimate metric distance, time-to-collision, or right-of-way.
5. **Human review:** keeps uncertain outputs visible and records reviewer decisions rather than treating model output as ground truth.
6. **LLM boundary:** the summary is generated from aggregated detections and heuristic flags, not raw frames. It should not invent perception results or treat image-space distances as physical measurements.

## Potential next steps

- Replace centroid tracking with ByteTrack and compare identity switches.
- Add a labeled evaluation dataset and event-level matching.
- Add camera calibration/depth estimation before making physical-distance claims.
- Add asynchronous job processing, model versioning, and structured telemetry.
- Add prompt/version evaluation and structured logging for LLM-generated summaries.
- Add scenario generation using CARLA and repeatable test cases.

## Interview positioning

Describe this as an independent autonomous-driving-inspired video analytics prototype. Be precise about what you implemented versus what comes from pretrained models. Do not claim employment or project experience at Zoox, Tesla, Waymo, or Meta based on this repository.
