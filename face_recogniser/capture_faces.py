import argparse
import time

import cv2

from common import FACES_DIR, create_detector, extract_faces


def main():
    parser = argparse.ArgumentParser(description="Capture face images for one person.")
    parser.add_argument("name", help="Person name used as the training subfolder")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be at least 1")

    person_dir = FACES_DIR / args.name.strip()
    person_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    detector = None
    initial_saved = len(list(person_dir.glob("*.jpg")))
    saved = initial_saved
    last_capture = 0.0

    print(f"Capturing for '{args.name}' in {person_dir}")
    print("Press 'q' or Escape to stop.")

    try:
        while saved < args.samples:
            ok, frame = capture.read()
            if not ok:
                print("Failed to read a frame from the camera.")
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]
            if detector is None:
                detector = create_detector(width, height)
            else:
                detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            if faces is not None:
                extracted_faces = extract_faces(frame, faces)

                for face_image, (x, y, face_width, face_height) in extracted_faces:
                    cv2.rectangle(frame, (x, y), (x + face_width, y + face_height), (0, 255, 0), 2)

                    now = time.monotonic()
                    if len(extracted_faces) == 1 and now - last_capture >= args.interval:
                        saved += 1
                        output_path = person_dir / f"{args.name}_{saved:03d}.jpg"
                        cv2.imwrite(str(output_path), face_image)
                        last_capture = now
                        print(f"Saved {saved}/{args.samples}: {output_path}")
                        break

            cv2.putText(frame, f"Captured: {saved}/{args.samples}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Capture Training Face", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(f"Finished: saved {saved - initial_saved} new frames")


if __name__ == "__main__":
    main()
