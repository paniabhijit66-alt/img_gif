import argparse
from pathlib import Path
from urllib.request import urlretrieve

import cv2


MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def ensure_model(model_path: Path) -> None:
    if model_path.exists():
        return

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading YuNet model to {model_path}...")
    urlretrieve(MODEL_URL, model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="YuNet real-time face detection.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--model", type=Path, default=Path("models/face_detection_yunet_2023mar.onnx"))
    parser.add_argument("--score", type=float, default=0.7, help="Detection confidence threshold")
    parser.add_argument("--nms", type=float, default=0.3, help="Non-maximum suppression threshold")
    parser.add_argument("--top-k", type=int, default=5000, help="Maximum detections to keep")
    parser.add_argument("--mirror", action="store_true", help="Mirror the preview")
    args = parser.parse_args()

    if not hasattr(cv2, "FaceDetectorYN_create"):
        raise RuntimeError("This OpenCV build does not provide FaceDetectorYN_create")

    ensure_model(args.model)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    detector = None

    print("Camera started. Press 'q' or Escape to quit.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Failed to read a frame from the camera.")
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]
            if detector is None:
                detector = cv2.FaceDetectorYN_create(
                    str(args.model), "", (width, height), args.score, args.nms, args.top_k
                )
            else:
                detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            if faces is not None:
                for face in faces:
                    x, y, face_width, face_height = face[:4].astype(int)
                    center = (x + face_width // 2, y + face_height // 2)
                    axes = (face_width // 2, face_height // 2)
                    confidence = float(face[-1])

                    cv2.ellipse(frame, center, axes, 0, 0, 360, (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{confidence:.2f}",
                        (x, max(y - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                    landmarks = []
                    for index in range(5):
                        landmark_x, landmark_y = face[4 + index * 2:6 + index * 2].astype(int)
                        landmarks.append((landmark_x, landmark_y))

                    connections = ((0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4))
                    for start, end in connections:
                        cv2.line(frame, landmarks[start], landmarks[end], (255, 0, 0), 1, cv2.LINE_AA)

                    for landmark_x, landmark_y in landmarks:
                        cv2.circle(frame, (landmark_x, landmark_y), 2, (255, 0, 0), -1)

            count = 0 if faces is None else len(faces)
            cv2.putText(frame, f"Faces: {count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Live Face Detection V2 - YuNet", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
