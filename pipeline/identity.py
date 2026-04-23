from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image


@dataclass
class IdentityFeatures:
    embedding: np.ndarray
    face_kps_image: Image.Image
    bbox: Tuple[int, int, int, int]


def draw_kps(image_pil: Image.Image, kps: np.ndarray) -> Image.Image:
    """
    Re-implementation of InstantID keypoint drawing helper.
    """
    image = np.array(image_pil)
    out = np.zeros_like(image)

    limb_colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    point_colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
    ]
    pairs = [(0, 2), (1, 2), (3, 2), (4, 2)]

    for idx, (s, e) in enumerate(pairs):
        p1 = tuple(kps[s].astype(int))
        p2 = tuple(kps[e].astype(int))
        cv2.line(out, p1, p2, limb_colors[idx % len(limb_colors)], 4)

    for idx, p in enumerate(kps):
        cv2.circle(out, tuple(p.astype(int)), 6, point_colors[idx], -1)

    return Image.fromarray(out)


class InsightFaceExtractor:
    def __init__(self, det_size: Tuple[int, int] = (640, 640)) -> None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        model_root = Path.home() / ".insightface"
        self._repair_nested_model_dir(model_root / "models", "antelopev2")

        # Prefer antelopev2 (recommended by InstantID). Fallback to buffalo_l.
        init_errors = []
        for model_name in ("antelopev2", "buffalo_l"):
            try:
                self.app = FaceAnalysis(name=model_name, root=str(model_root), providers=providers)
                self.app.prepare(ctx_id=0, det_size=det_size)
                self.model_name = model_name
                break
            except Exception as exc:
                init_errors.append(f"{model_name}: {exc}")
        else:
            raise RuntimeError(
                "Failed to initialize InsightFace models. "
                + " | ".join(init_errors)
            )

    @staticmethod
    def _repair_nested_model_dir(model_root: Path, model_name: str) -> None:
        """
        Some InsightFace zips extract as models/<name>/<name>/*.onnx.
        FaceAnalysis expects models/<name>/*.onnx. Auto-flatten when needed.
        """
        outer = model_root / model_name
        nested = outer / model_name
        if not nested.exists():
            return
        onnx_files = list(nested.glob("*.onnx"))
        if not onnx_files:
            return
        outer.mkdir(parents=True, exist_ok=True)
        for src in onnx_files:
            dst = outer / src.name
            if not dst.exists():
                shutil.move(str(src), str(dst))

    def extract(self, image: Image.Image) -> IdentityFeatures:
        cv_img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        faces = self.app.get(cv_img)
        if not faces:
            raise ValueError("No face detected in selfie. Please provide a clear frontal selfie.")

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embedding = face.embedding.astype(np.float32)

        kps_img = draw_kps(image, face.kps)
        bbox = tuple(int(v) for v in face.bbox.tolist())

        return IdentityFeatures(embedding=embedding, face_kps_image=kps_img, bbox=bbox)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)
