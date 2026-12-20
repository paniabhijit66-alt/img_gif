import argparse

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Display camera feed and detect faces.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--scale", type=float, default=1.1, help="Cascade scale factor")
    parser.add_argument("--neighbors", type=int, default=5, help="Minimum neighboring detections")
    parser.add_argument("--mirror", action="store_true", help="Mirror the preview")
    args = parser.parse_args()

    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            "OpenCV is missing CascadeClassifier. Reinstall dependencies with "
            "python -m pip install -r requirements.txt"
        )

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(cascade_path)
    if face_detector.empty():
        raise RuntimeError("Could not load the OpenCV face detector model")

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    print("Camera started. Press 'q' or Escape to quit.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Failed to read a frame from the camera.")
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=args.scale,
                minNeighbors=args.neighbors,
                minSize=(30, 30),
            )

            for x, y, width, height in faces:
                center = (x + width // 2, y + height // 2)
                axes = (width // 2, height // 2)
                cv2.ellipse(frame, center, axes, 0, 0, 360, (0, 255, 0), 2)

            label = f"Faces: {len(faces)}"
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Live Face Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
