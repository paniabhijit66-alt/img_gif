import argparse
import subprocess
import time
from collections import deque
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


def detect_direction(landmarks, yaw_threshold=0.18, pitch_threshold=0.12):
    right_eye, left_eye, nose, right_mouth, left_mouth = landmarks

    eye_mid_x = (right_eye[0] + left_eye[0]) / 2
    eye_mid_y = (right_eye[1] + left_eye[1]) / 2
    eye_distance = max(abs(right_eye[0] - left_eye[0]), 1)

    yaw = (nose[0] - eye_mid_x) / eye_distance

    mouth_mid_y = (right_mouth[1] + left_mouth[1]) / 2
    eye_to_mouth = abs(mouth_mid_y - eye_mid_y)
    if eye_to_mouth < 1:
        return "CENTER", 0.0

    pitch_ratio = (nose[1] - eye_mid_y) / eye_to_mouth
    pitch_deviation = pitch_ratio - 0.5

    if abs(yaw) >= yaw_threshold:
        direction = "LEFT" if yaw < 0 else "RIGHT"
        confidence = min(abs(yaw) / yaw_threshold - 0.5, 1.0)
    elif pitch_deviation <= -pitch_threshold:
        direction = "UP"
        confidence = min(abs(pitch_deviation) / pitch_threshold, 1.0)
    elif pitch_deviation >= pitch_threshold:
        direction = "DOWN"
        confidence = min(abs(pitch_deviation) / pitch_threshold, 1.0)
    else:
        direction = "CENTER"
        yaw_distance = abs(yaw) / yaw_threshold
        pitch_distance = abs(pitch_deviation) / pitch_threshold
        confidence = max(0.0, 1.0 - max(yaw_distance, pitch_distance))

    confidence = max(0.0, confidence)
    return direction, confidence


def create_speech_engine(rate=175):
    try:
        startup_result = subprocess.run(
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
            input="Text to speech ready",
            text=True,
            capture_output=True,
            timeout=10,
        )
        if startup_result.returncode != 0:
            raise RuntimeError(startup_result.stderr.strip() or "PowerShell TTS failed")

        print("TTS ready: Windows System.Speech")
        return {"rate": rate}
    except Exception as error:
        print(f"TTS unavailable: {error}")
        return None


def speak_direction(engine, direction):
    if engine is None:
        return

    result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Volume = 100; "
            f"$s.Rate = {max(-10, min(10, (engine['rate'] - 175) // 10))}; "
            "$s.Speak([Console]::In.ReadToEnd())",
        ],
        input=f"Looking {direction.lower()}",
        text=True,
        capture_output=True,
        timeout=10,
    )
    if result.returncode != 0:
        print(f"TTS playback failed: {result.stderr.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="YuNet face direction detection.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--model", type=Path, default=Path("models/face_detection_yunet_2023mar.onnx"))
    parser.add_argument("--score", type=float, default=0.7, help="Detection confidence threshold")
    parser.add_argument("--nms", type=float, default=0.3, help="NMS threshold")
    parser.add_argument("--yaw", type=float, default=0.18, help="Left/right threshold")
    parser.add_argument("--pitch", type=float, default=0.12, help="Up/down threshold")
    parser.add_argument("--mirror", action="store_true", help="Mirror the preview")
    parser.add_argument("--tts", action=argparse.BooleanOptionalAction, default=True,
                        help="Speak detected directions (use --no-tts to disable)")
    parser.add_argument("--tts-rate", type=int, default=175, help="Speech rate in words per minute")
    parser.add_argument("--tts-cooldown", type=float, default=1.5, help="Minimum seconds between announcements")
    args = parser.parse_args()

    ensure_model(args.model)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    detector = None
    direction_history = deque(maxlen=5)
    speech_engine = None
    last_spoken_direction = None
    last_speech_time = 0.0

    if args.tts:
        speech_engine = create_speech_engine(args.tts_rate)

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
                    str(args.model), "", (width, height), args.score, args.nms, 5000
                )
            else:
                detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            if faces is not None:
                for face in faces:
                    x, y, face_width, face_height = face[:4].astype(int)
                    center = (x + face_width // 2, y + face_height // 2)
                    axes = (face_width // 2, face_height // 2)

                    cv2.ellipse(frame, center, axes, 0, 0, 360, (0, 255, 0), 2)

                    landmarks = [
                        tuple(point.astype(int))
                        for point in face[4:14].reshape(5, 2)
                    ]

                    connections = ((0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4))
                    for start, end in connections:
                        cv2.line(frame, landmarks[start], landmarks[end], (255, 0, 0), 1, cv2.LINE_AA)
                    for landmark in landmarks:
                        cv2.circle(frame, landmark, 2, (255, 0, 0), -1)

                    direction, confidence = detect_direction(
                        landmarks, args.yaw, args.pitch
                    )
                    direction_history.append(direction)

                    counts = {name: direction_history.count(name) for name in set(direction_history)}
                    stable_direction = max(counts, key=counts.get)

                    label = f"Looking: {stable_direction} ({confidence:.0%})"
                    cv2.putText(
                        frame,
                        label,
                        (x, max(y - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                    now = time.monotonic()
                    can_announce = (
                        speech_engine is not None
                        and stable_direction != last_spoken_direction
                        and now - last_speech_time >= args.tts_cooldown
                    )
                    if can_announce:
                        print(f"TTS speaking: Looking {stable_direction.lower()}")
                        speak_direction(speech_engine, stable_direction)
                        last_spoken_direction = stable_direction
                        last_speech_time = time.monotonic()

            count = 0 if faces is None else len(faces)
            cv2.putText(frame, f"Faces: {count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Live Face Direction V3 - YuNet", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
