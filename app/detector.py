"""YOLO detector wrapper. Model weights are downloaded by Ultralytics on first use."""

from ultralytics import YOLO


VEHICLE_AND_PERSON_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


class ObjectDetector:
    def __init__(self, model_name: str = "yolo11n.pt", confidence: float = 0.35):
        self.model = YOLO(model_name)
        self.confidence = confidence

    def detect(self, frame):
        results = self.model.predict(frame, conf=self.confidence, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls.item())
                label = self.model.names[class_id]
                if label not in VEHICLE_AND_PERSON_CLASSES:
                    continue

                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                detections.append({
                    "class_name": label,
                    "class_id": class_id,
                    "confidence": float(box.conf.item()),
                    "bbox": [x1, y1, x2, y2],
                })
        return detections
