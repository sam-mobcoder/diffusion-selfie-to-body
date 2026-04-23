from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    return torch.Generator(device="cuda").manual_seed(seed)


def load_and_resize(image_path: str, size: Tuple[int, int] = (1024, 1024)) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    return image.resize(size, Image.Resampling.LANCZOS)


def save_image(image: Image.Image, output_path: str) -> None:
    ensure_dir(Path(output_path).parent)
    image.save(output_path)


def pil_to_cv(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def cv_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def normalize_lighting(reference: Image.Image, target: Image.Image) -> Image.Image:
    """
    Match brightness/color distribution of target to reference in LAB space.
    This helps keep output set visually consistent.
    """
    ref = pil_to_cv(reference)
    tgt = pil_to_cv(target)

    ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB).astype(np.float32)

    ref_mean, ref_std = cv2.meanStdDev(ref_lab)
    tgt_mean, tgt_std = cv2.meanStdDev(tgt_lab)

    adjusted = (tgt_lab - tgt_mean.reshape(1, 1, 3)) * (
        (ref_std.reshape(1, 1, 3) + 1e-6) / (tgt_std.reshape(1, 1, 3) + 1e-6)
    ) + ref_mean.reshape(1, 1, 3)
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)

    out = cv2.cvtColor(adjusted, cv2.COLOR_LAB2BGR)
    return cv_to_pil(out)


def match_scene_colors(scene: Image.Image, generated: Image.Image) -> Image.Image:
    """
    Blend generated colors toward scene colors for more natural realism.
    """
    matched = normalize_lighting(scene, generated)
    s = np.array(scene.convert("RGB"), dtype=np.float32)
    g = np.array(matched.convert("RGB"), dtype=np.float32)
    out = (0.2 * s) + (0.8 * g)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def upscale_to_4k_vertical(image: Image.Image, target_size: Tuple[int, int] = (2160, 3840)) -> Image.Image:
    """
    Upscale to 4K vertical (2160x3840) with high-quality resampling and mild sharpening.
    """
    target_w, target_h = target_size
    src = np.array(image.convert("RGB"))
    upscaled = cv2.resize(src, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    # Mild unsharp mask for perceived detail enhancement.
    blurred = cv2.GaussianBlur(upscaled, (0, 0), sigmaX=1.2, sigmaY=1.2)
    sharp = cv2.addWeighted(upscaled, 1.25, blurred, -0.25, 0)
    sharp = np.clip(sharp, 0, 255).astype(np.uint8)
    return Image.fromarray(sharp)


def torch_dtype_from_device(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.float16
    return torch.float32


def is_cuda_available() -> bool:
    return torch.cuda.is_available()


def resolve_device() -> str:
    return "cuda" if is_cuda_available() else "cpu"


def env_or_default(key: str, default: str) -> str:
    return os.environ.get(key, default)
