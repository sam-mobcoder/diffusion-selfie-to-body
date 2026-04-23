from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import DPTForDepthEstimation, DPTImageProcessor

try:
    from controlnet_aux import OpenposeDetector
except Exception:  # pragma: no cover - optional runtime import
    try:
        from controlnet_aux.open_pose import OpenposeDetector  # type: ignore
    except Exception:
        OpenposeDetector = None

try:
    import mediapipe as mp
except Exception:  # pragma: no cover - optional runtime import
    mp = None


class SceneConditionExtractor:
    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._openpose = None
        self._depth_model = None
        self._depth_processor = None
        self._selfie_seg = None

    def _ensure_openpose(self):
        if self._openpose is not None:
            return
        if OpenposeDetector is None:
            raise RuntimeError("controlnet_aux OpenposeDetector is not available.")
        self._openpose = OpenposeDetector.from_pretrained("lllyasviel/Annotators")

    def _ensure_depth(self):
        if self._depth_model is not None and self._depth_processor is not None:
            return
        self._depth_processor = DPTImageProcessor.from_pretrained("Intel/dpt-hybrid-midas")
        self._depth_model = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas")
        self._depth_model.to(self.device)
        self._depth_model.eval()

    def _ensure_segmenter(self):
        if self._selfie_seg is not None:
            return
        if mp is None or not hasattr(mp, "solutions"):
            self._selfie_seg = None
            return
        self._selfie_seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    @staticmethod
    def _estimate_person_bbox(scene_image: Image.Image) -> Tuple[int, int, int, int]:
        rgb = np.array(scene_image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        rects, weights = hog.detectMultiScale(gray, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) > 0:
            best = int(np.argmax(weights)) if len(weights) > 0 else 0
            x, y, bw, bh = rects[best]
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w - 1, x + bw)
            y2 = min(h - 1, y + bh)
            return (x1, y1, x2, y2)
        # fallback center full-body area
        cx, cy = w // 2, h // 2
        bw, bh = int(w * 0.28), int(h * 0.7)
        return (max(0, cx - bw // 2), max(0, cy - bh // 2), min(w - 1, cx + bw // 2), min(h - 1, cy + bh // 2))

    def _extract_pose_map_bbox_prior(self, scene_image: Image.Image) -> Image.Image:
        rgb = np.array(scene_image.convert("RGB"))
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = self._estimate_person_bbox(scene_image)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        cx = (x1 + x2) // 2
        top = y1
        bottom = y2
        shoulder_y = int(top + (bottom - top) * 0.2)
        hip_y = int(top + (bottom - top) * 0.55)
        knee_y = int(top + (bottom - top) * 0.78)
        arm_y = int(top + (bottom - top) * 0.35)

        left_sh = (int(cx - (x2 - x1) * 0.22), shoulder_y)
        right_sh = (int(cx + (x2 - x1) * 0.22), shoulder_y)
        left_hip = (int(cx - (x2 - x1) * 0.14), hip_y)
        right_hip = (int(cx + (x2 - x1) * 0.14), hip_y)
        left_knee = (int(cx - (x2 - x1) * 0.12), knee_y)
        right_knee = (int(cx + (x2 - x1) * 0.12), knee_y)
        left_ankle = (int(cx - (x2 - x1) * 0.10), bottom)
        right_ankle = (int(cx + (x2 - x1) * 0.10), bottom)
        left_elbow = (int(cx - (x2 - x1) * 0.32), arm_y)
        right_elbow = (int(cx + (x2 - x1) * 0.32), arm_y)
        left_wrist = (int(cx - (x2 - x1) * 0.40), int(arm_y + (bottom - top) * 0.08))
        right_wrist = (int(cx + (x2 - x1) * 0.40), int(arm_y + (bottom - top) * 0.08))
        neck = (cx, shoulder_y - int((bottom - top) * 0.05))

        edges = [
            (neck, left_sh), (neck, right_sh), (left_sh, left_elbow), (left_elbow, left_wrist),
            (right_sh, right_elbow), (right_elbow, right_wrist), (left_sh, left_hip), (right_sh, right_hip),
            (left_hip, right_hip), (left_hip, left_knee), (left_knee, left_ankle), (right_hip, right_knee),
            (right_knee, right_ankle),
        ]
        for a, b in edges:
            cv2.line(canvas, a, b, (0, 255, 255), 6)
        for p in [neck, left_sh, right_sh, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle]:
            cv2.circle(canvas, p, 5, (255, 255, 255), -1)
        return Image.fromarray(canvas)

    def extract_pose_map(self, scene_image: Image.Image) -> Image.Image:
        if OpenposeDetector is not None:
            self._ensure_openpose()
            if self._openpose is not None:
                # detect_resolution/image_resolution keep full-body structure from the scene person.
                return self._openpose(scene_image, detect_resolution=1024, image_resolution=1024)
        return self._extract_pose_map_bbox_prior(scene_image)

    def extract_depth_map(self, scene_image: Image.Image) -> Image.Image:
        self._ensure_depth()
        inputs = self._depth_processor(images=scene_image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.no_grad():
            depth = self._depth_model(pixel_values=pixel_values).predicted_depth

        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1),
            size=scene_image.size[::-1],
            mode="bicubic",
            align_corners=False,
        ).squeeze(1)
        depth = depth[0].detach().cpu().numpy()
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth_uint8 = (depth * 255.0).astype(np.uint8)
        return Image.fromarray(depth_uint8).convert("RGB")

    def pose_bbox_from_map(self, pose_map: Image.Image, pad_ratio: float = 0.12) -> Tuple[int, int, int, int]:
        arr = np.array(pose_map.convert("RGB"))
        nonzero = np.any(arr > 8, axis=2)
        ys, xs = np.where(nonzero)
        h, w = arr.shape[:2]
        if len(xs) == 0 or len(ys) == 0:
            return (0, 0, w, h)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        px = int(bw * pad_ratio)
        py = int(bh * pad_ratio)
        x1 = max(0, x1 - px)
        y1 = max(0, y1 - py)
        x2 = min(w - 1, x2 + px)
        y2 = min(h - 1, y2 + py)
        return (x1, y1, x2, y2)

    def person_mask(self, image: Image.Image) -> np.ndarray:
        """
        Returns uint8 mask in [0,255] for foreground person.
        """
        self._ensure_segmenter()
        rgb = np.array(image.convert("RGB"))
        if self._selfie_seg is None:
            # Fallback: broad center prior if mediapipe is unavailable.
            h, w = rgb.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.2), int(h * 0.45)), 0, 0, 360, 255, -1)
            return cv2.GaussianBlur(mask, (0, 0), 11)

        result = self._selfie_seg.process(rgb)
        m = (result.segmentation_mask * 255.0).astype(np.uint8)
        m = cv2.GaussianBlur(m, (0, 0), 3)
        return m

    def composite_generated_person(
        self,
        scene_image: Image.Image,
        generated_image: Image.Image,
        pose_map: Image.Image,
    ) -> Image.Image:
        """
        Keep the original scene; replace only person region from generated result.
        """
        scene = np.array(scene_image.convert("RGB"), dtype=np.float32)
        gen = np.array(generated_image.convert("RGB"), dtype=np.float32)
        h, w = scene.shape[:2]

        x1, y1, x2, y2 = self.pose_bbox_from_map(pose_map)
        # Strong person replacement in detected person box with soft edge feather.
        roi_scene = scene[y1 : y2 + 1, x1 : x2 + 1]
        roi_gen = gen[y1 : y2 + 1, x1 : x2 + 1]
        if roi_scene.size == 0 or roi_gen.size == 0:
            return Image.fromarray(scene.astype(np.uint8))

        # Match ROI brightness so inserted person follows scene lighting.
        scene_lab = cv2.cvtColor(roi_scene.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        gen_lab = cv2.cvtColor(roi_gen.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        s_mean, s_std = cv2.meanStdDev(scene_lab)
        g_mean, g_std = cv2.meanStdDev(gen_lab)
        gen_lab = (gen_lab - g_mean.reshape(1, 1, 3)) * ((s_std.reshape(1, 1, 3) + 1e-6) / (g_std.reshape(1, 1, 3) + 1e-6)) + s_mean.reshape(1, 1, 3)
        roi_gen_matched = cv2.cvtColor(np.clip(gen_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

        # Build elliptical feather mask inside bbox; center remains strong replacement.
        bh, bw = roi_scene.shape[:2]
        mask = np.zeros((bh, bw), dtype=np.float32)
        cv2.ellipse(mask, (bw // 2, bh // 2), (max(1, int(bw * 0.45)), max(1, int(bh * 0.48))), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(3, bw // 35), sigmaY=max(3, bh // 35))
        # Ensure person is clearly visible.
        mask = np.clip(mask * 1.35, 0.0, 1.0)
        alpha = mask[..., None]

        blended_roi = (alpha * roi_gen_matched) + ((1.0 - alpha) * roi_scene)
        out = scene.copy()
        out[y1 : y2 + 1, x1 : x2 + 1] = blended_roi
        out = np.clip(out, 0, 255).astype(np.uint8)
        return Image.fromarray(out)


def resolve_generation_size(scene_image: Image.Image, max_side: int = 1536) -> Tuple[int, int]:
    """
    Keep scene aspect ratio while constraining max side to limit VRAM.
    """
    w, h = scene_image.size
    scale = max_side / max(w, h)
    new_w = int(round(w * scale / 64) * 64)
    new_h = int(round(h * scale / 64) * 64)
    new_w = max(640, new_w)
    new_h = max(640, new_h)
    return new_w, new_h


def scene_name_from_path(scene_path: str) -> str:
    return Path(scene_path).stem.replace("_", " ").strip()
