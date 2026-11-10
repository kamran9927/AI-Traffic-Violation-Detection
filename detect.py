import argparse
import cv2
import pandas as pd
from ultralytics import YOLO

VIOLATION_LABELS = {"no-helmet"}


def stream_video(video_path, model_path, conf=0.4, output_path=None):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    writer = None
    if output_path:
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    violations = {}
    all_ids = set()
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1

        result = model.track(frame, persist=True, conf=conf, tracker="bytetrack.yaml", verbose=False)[0]

        if result.boxes.id is not None:
            ids = result.boxes.id.int().tolist()
            classes = result.boxes.cls.int().tolist()
            scores = result.boxes.conf.tolist()
            for track_id, cls, score in zip(ids, classes, scores):
                all_ids.add(track_id)
                label = result.names[cls]
                if label.lower() in VIOLATION_LABELS and track_id not in violations:
                    violations[track_id] = {
                        "track_id": track_id,
                        "violation": label,
                        "frame": frame_no,
                        "time_sec": round(frame_no / fps, 2),
                        "confidence": round(score, 2),
                    }

        annotated = result.plot()
        cv2.putText(annotated, f"Violations: {len(violations)}  Tracked: {len(all_ids)}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if writer:
            writer.write(annotated)

        yield cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), violations, len(all_ids), frame_no / total_frames

    cap.release()
    if writer:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default="runs/helmet/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--out", default="output.mp4")
    args = parser.parse_args()

    violations = {}
    total = 0
    for _, violations, total, _ in stream_video(args.video, args.model, args.conf, args.out):
        pass

    df = pd.DataFrame(list(violations.values()))
    df.to_csv("violations.csv", index=False)
    print(f"Total tracked: {total}, Violations: {len(violations)}")
