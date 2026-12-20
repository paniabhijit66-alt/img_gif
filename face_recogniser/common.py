from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
import onnxruntime as ort


PROJECT_DIR = Path(__file__).resolve().parent
FACES_DIR = PROJECT_DIR / "faces"
MODEL_PATH = PROJECT_DIR.parent / "models" / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = PROJECT_DIR / "face_recognition_sface_2021dec.onnx"
EMBEDDINGS_PATH = PROJECT_DIR / "face_embeddings.npz"
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


def ensure_sface_model():
    if SFACE_MODEL_PATH.exists():
        return

    print(f"Downloading SFace model to {SFACE_MODEL_PATH}...")
    urlretrieve(SFACE_MODEL_URL, SFACE_MODEL_PATH)


class SFaceRecognizer:
    def __init__(self):
        ensure_sface_model()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(SFACE_MODEL_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        self.target_landmarks = np.array([
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ], dtype=np.float32)

    def align_and_feature(self, image, landmarks):
        transform = cv2.getAffineTransform(
            np.asarray(landmarks[:3], dtype=np.float32),
            self.target_landmarks[:3],
        )
        aligned = cv2.warpAffine(
            image,
            transform,
            (112, 112),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32).transpose(2, 0, 1)[None]
        tensor = (tensor - 127.5) / 128.0

        embedding = self.session.run(
            [self.output_name],
            {self.input_name: tensor},
        )[0].flatten()
        embedding = embedding / max(np.linalg.norm(embedding), 1e-10)
        return embedding


def create_recognizer():
    return SFaceRecognizer()


def create_detector(width, height, score=0.7, nms=0.3):
    if not hasattr(cv2, "FaceDetectorYN_create"):
        raise RuntimeError("OpenCV does not provide FaceDetectorYN_create")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YuNet model not found: {MODEL_PATH}. Run live_face_v2.py once to download it."
        )

    return cv2.FaceDetectorYN_create(
        str(MODEL_PATH), "", (width, height), score, nms, 5000
    )


def extract_faces(frame, faces, margin=0.12):
    height, width = frame.shape[:2]
    extracted = []

    for face in faces:
        x, y, face_width, face_height = face[:4].astype(int)
        margin_x = int(face_width * margin)
        margin_y = int(face_height * margin)
        left = max(0, x - margin_x)
        top = max(0, y - margin_y)
        right = min(width, x + face_width + margin_x)
        bottom = min(height, y + face_height + margin_y)

        face_image = frame[top:bottom, left:right]
        if face_image.size:
            extracted.append((face_image, (left, top, right - left, bottom - top)))

    return extracted
