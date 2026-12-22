"""Streamlit upload, analysis, and human-review dashboard."""

import json
from pathlib import Path

from google.genai import errors
import streamlit as st

from app.pipeline import analyze_video
from app.database import connect, save_event, fetch_events, review_event
from app.ai_agent import summarize_video


st.set_page_config(page_title="SceneLens", layout="wide")
st.title("SceneLens - Video Intelligence")
st.caption("Computer-vision-assisted scene review. Flags are heuristic and require human validation.")


uploaded = st.file_uploader("Upload a driving or simulation video", type=["mp4", "mov", "avi"])
col1, col2 = st.columns(2)
with col1:
    interval = st.selectbox("Process every Nth frame", [1, 2, 3, 5], index=2)
with col2:
    confidence = st.slider("Detection confidence", 0.1, 0.9, 0.35, 0.05)


if uploaded and st.button("Analyze video", type="primary"):
    Path("data/input").mkdir(parents=True, exist_ok=True)
    Path("data/output").mkdir(parents=True, exist_ok=True)
    input_path = Path("data/input") / uploaded.name
    input_path.write_bytes(uploaded.getbuffer())
    output_path = str(Path("data/output") / f"annotated_{input_path.stem}.mp4")

    # The same event records shown in the review queue are saved during analysis.
    with st.spinner("Running object detection, tracking, and event heuristics..."):
        result = analyze_video(str(input_path), output_path, interval, confidence)
        conn = connect()
        for frame in result["frames"]:
            for event in frame["events"]:
                save_event(conn, uploaded.name, frame["frame_number"],
                           frame["timestamp_seconds"], event)

    st.session_state["last_result"] = result
    st.session_state["last_video"] = uploaded.name

    with st.spinner("Generating video summary..."):
        try:
            st.session_state["last_summary"] = summarize_video(result["frames"])
            st.session_state.pop("last_summary_error", None)
        except (errors.APIError, RuntimeError) as error:
            st.session_state.pop("last_summary", None)
            st.session_state["last_summary_error"] = str(error)


result = st.session_state.get("last_result")
if result:
    st.subheader("Analysis results")
    a, b, c = st.columns(3)
    a.metric("Frames processed", result["frames_processed"])
    b.metric("Processing time (s)", result["elapsed_seconds"])
    c.metric("Processing FPS", result["processing_fps"])
    if Path(result["output_path"]).exists():
        st.video(result["output_path"])

    st.markdown("### Video summary")
    if "last_summary_error" in st.session_state:
        st.error(f"Could not generate video summary: {st.session_state['last_summary_error']}")
    else:
        st.write(st.session_state.get("last_summary", ""))
    event_count = sum(len(frame["events"]) for frame in result["frames"])
    st.write(f"Potential proximity events flagged: **{event_count}**")

st.divider()
st.subheader("Human review queue")
conn = connect()
rows = fetch_events(conn)
if not rows:
    st.info("No stored events yet. Upload a video to create review items.")
else:
    for row in rows:
        event_id, video_name, frame_no, timestamp, payload, status, note = row
        event = json.loads(payload)
        with st.expander(f"#{event_id} · {event['event_type']} · {status}"):
            st.json({"video": video_name, "frame": frame_no, "timestamp": timestamp, **event})
            new_status = st.selectbox("Review decision", ["pending", "approved", "rejected", "uncertain"],
                                      index=["pending", "approved", "rejected", "uncertain"].index(status),
                                      key=f"status_{event_id}")
            new_note = st.text_input("Reviewer note", value=note, key=f"note_{event_id}")
            if st.button("Save review", key=f"save_{event_id}"):
                if new_status == "pending":
                    st.warning("Choose an actual review decision.")
                else:
                    review_event(conn, event_id, new_status, new_note)
                    st.success("Review saved. Refresh the page to see the updated status.")
