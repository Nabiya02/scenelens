import json
from types import SimpleNamespace

from app import ai_agent


def test_summarize_video_sends_aggregated_observations_to_gemini(monkeypatch):
    interactions = SimpleNamespace()

    def create_interaction(**kwargs):
        interactions.request = kwargs
        return SimpleNamespace(output_text="A car and person appear in the sampled frames.")

    interactions.create = create_interaction

    class FakeClient:
        def __init__(self, api_key):
            assert api_key == "test-key"
            self.interactions = interactions

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(ai_agent.genai, "Client", FakeClient)
    loaded_dotenv = []
    monkeypatch.setattr(ai_agent, "load_dotenv", loaded_dotenv.append)

    frames = [
        {
            "frame_number": 0,
            "timestamp_seconds": 0.0,
            "objects": [
                {"class_name": "car", "track_id": 1, "bbox": [1, 2, 30, 40]},
                {"class_name": "person", "track_id": 2, "bbox": [35, 2, 55, 40]},
            ],
            "events": [{
                "object_1": "car_1",
                "object_2": "person_2",
                "distance_pixels": 20.0,
            }],
        }
    ]

    summary = ai_agent.summarize_video(frames)

    assert summary == "A car and person appear in the sampled frames."
    observations = json.loads(interactions.request["input"])
    assert observations["detected_track_count"] == 2
    assert observations["proximity_flags"][0]["frames_flagged"] == 1
    assert "bbox" not in interactions.request["input"]
    assert interactions.request["store"] is False
    assert loaded_dotenv == [ai_agent.Path(ai_agent.__file__).resolve().parents[1] / ".env"]


def test_summarize_video_without_detections_does_not_need_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ai_agent, "load_dotenv", lambda _: None)

    assert ai_agent.summarize_video([{"objects": [], "events": []}]) == (
        "No supported objects were detected in the sampled video frames."
    )
