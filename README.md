# img_gif

Convert a video to GIF with `inrgif`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Convert a video to GIF:

```powershell
python sample.py path\to\video.mp4 -o output.gif
```

Run the live camera face detector:

```powershell
python live_face.py --mirror
```

Press `q` or `Escape` to close the camera window. Use `--camera 1` if the webcam is not device 0.

Run the newer YuNet face detector:

```powershell
python live_face_v2.py --mirror
```

YuNet downloads `models/face_detection_yunet_2023mar.onnx` automatically on first run. Confidence can be adjusted with `--score` and non-maximum suppression with `--nms`.

Run the V3 head-direction detector:

```powershell
python live_face_v3.py --mirror
```

V3 detects `CENTER`, `LEFT`, `RIGHT`, `UP`, and `DOWN`. Use `--yaw` to adjust left/right sensitivity and `--pitch` to adjust up/down sensitivity. When `--mirror` is enabled, left and right match the direction shown on the mirrored preview.

Spoken direction announcements are enabled by default:

```powershell
python live_face_v3.py --mirror
```

TTS announcements use Windows `System.Speech`, speak only when a stable direction changes, and wait between messages. Use `--no-tts` to disable speech. Adjust the speech rate and announcement spacing with `--tts-rate` and `--tts-cooldown`.

## Face Recogniser

Capture a person's face samples, extract SFace deep-learning embeddings, and recognise faces live:

```powershell
python face_recogniser/capture_faces.py "Person Name" --mirror --samples 30
python face_recogniser/train_faces.py
python face_recogniser/recognise_faces.py --mirror
```

See [face_recogniser/README.md](face_recogniser/README.md) for details.
