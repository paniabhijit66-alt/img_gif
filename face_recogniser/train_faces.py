import argparse

import cv2
import numpy as np

from common import EMBEDDINGS_PATH, FACES_DIR, create_detector, create_recognizer


def main():
    parser = argparse.ArgumentParser(description="Train SFace embeddings from face_recogniser/faces subfolders.")
    parser.parse_args()

    embeddings_by_name = {}

    person_dirs = sorted(path for path in FACES_DIR.iterdir() if path.is_dir()) if FACES_DIR.exists() else []
    if not person_dirs:
        raise RuntimeError(f"No person folders found in {FACES_DIR}")

    sface = create_recognizer()

    for person_dir in person_dirs:
        person_images = sorted([
            path for path in person_dir.iterdir()
            if path.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])

        if not person_images:
            print(f"Skipping empty folder: {person_dir.name}")
            continue

        person_embeddings = []
        detector = None
        skipped = 0

        for image_path in person_images:
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            height, width = image.shape[:2]
            if detector is None:
                detector = create_detector(width, height)
            else:
                detector.setInputSize((width, height))

            _, faces = detector.detect(image)
            if faces is None:
                landmarks = np.array([
                    [width * 0.32, height * 0.38],
                    [width * 0.68, height * 0.38],
                    [width * 0.50, height * 0.56],
                    [width * 0.36, height * 0.73],
                    [width * 0.64, height * 0.73],
                ], dtype=np.float32)
            else:
                face = faces[0]
                landmarks = face[4:14].reshape(5, 2)
            embedding = sface.align_and_feature(image, landmarks)
            person_embeddings.append(embedding)

            if faces is None:
                skipped += 1

        if person_embeddings:
            embeddings_by_name[person_dir.name] = np.stack(person_embeddings)
            print(f"{person_dir.name}: {len(person_embeddings)} embeddings, {skipped} pre-cropped fallbacks")

    if not embeddings_by_name:
        raise RuntimeError("No valid face embeddings found")

    np.savez(str(EMBEDDINGS_PATH), embeddings=embeddings_by_name)

    print(f"Trained {sum(len(v) for v in embeddings_by_name.values())} images across {len(embeddings_by_name)} people")
    print(f"Embeddings: {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
