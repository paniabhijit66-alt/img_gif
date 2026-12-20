# Face Recogniser

This folder contains three tools:

1. `capture_faces.py`: creates `faces/<name>/` and captures face images.
2. `train_faces.py`: extracts SFace 128-dimensional embeddings from every subfolder.
3. `recognise_faces.py`: detects faces, recognises names, and speaks the name with Windows TTS.

## Capture samples

```powershell
python face_recogniser/capture_faces.py "Person Name" --mirror --samples 30
```

## Train

```powershell
python face_recogniser/train_faces.py
```

## Recognise

```powershell
python face_recogniser/recognise_faces.py --mirror
```

Use `--no-tts` to disable speech. Use `--threshold` to adjust cosine recognition sensitivity. A useful starting value is `0.363`; higher values are stricter.
