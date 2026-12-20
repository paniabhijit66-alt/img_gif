import argparse
import subprocess
import time

import cv2
import numpy as np

from common import EMBEDDINGS_PATH, create_detector, create_recognizer, extract_faces


def speak_windows(message):
    result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Volume = 100; "
            "$s.Rate = 0; "
            "$s.Speak([Console]::In.ReadToEnd())",
        ],
        input=message,
        text=True,
        capture_output=True,
        timeout=10,
    )
    if result.returncode != 0:
        print(f"TTS failed: {result.stderr.strip()}")


def cosine_similarity(first, second):
    first = first / max(np.linalg.norm(first), 1e-10)
    second = second / max(np.linalg.norm(second), 1e-10)
    return float(np.dot(first, second))


def main():
    parser = argparse.ArgumentParser(description="Recognise trained faces in a live camera feed.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.363,
                        help="Minimum SFace cosine similarity; higher is stricter")
    parser.add_argument("--cooldown", type=float, default=3.0)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--tts", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if not EMBEDDINGS_PATH.exists():
        raise RuntimeError("Run train_faces.py before recognition")

    stored = np.load(str(EMBEDDINGS_PATH), allow_pickle=True)
    embeddings_by_name = stored["embeddings"].item()
    sface = create_recognizer()

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    detector = None
    last_name = None
    last_spoken = 0.0

    print("Face recognition started. Press 'q' or Escape to quit.")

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
                detector = create_detector(width, height)
            else:
                detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            recognised_name = None
            if faces is not None:
                detected_faces = extract_faces(frame, faces)
                for face_index, face in enumerate(faces):
                    _, (x, y, face_width, face_height) = detected_faces[face_index]
                    landmarks = face[4:14].reshape(5, 2)
                    embedding = sface.align_and_feature(frame, landmarks)

                    name = "Unknown"
                    best_similarity = -1.0
                    for person_name, person_embeddings in embeddings_by_name.items():
                        similarity = max(cosine_similarity(embedding, saved) for saved in person_embeddings)
                        if similarity > best_similarity:
                            best_similarity = similarity
                            name = person_name

                    if best_similarity < args.threshold:
                        name = "Unknown"
                        colour = (0, 0, 255)
                    else:
                        colour = (0, 255, 0)

                    cv2.rectangle(frame, (x, y), (x + face_width, y + face_height), colour, 2)
                    cv2.putText(frame, f"{name} ({best_similarity:.2f})", (x, max(y - 10, 25)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)

                    if name != "Unknown":
                        recognised_name = name

            now = time.monotonic()
            if (
                args.tts
                and recognised_name is not None
                and recognised_name != last_name
                and now - last_spoken >= args.cooldown
            ):
                speak_windows(recognised_name)
                last_name = recognised_name
                last_spoken = now

            if recognised_name is None:
                last_name = None

            cv2.imshow("Face Recogniser", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
