from __future__ import annotations

import argparse
import platform
from pathlib import Path

import torch
from PIL import Image

from pipeline.generator import GeneratorConfig, InstantIDSceneGenerator
from pipeline.identity import InsightFaceExtractor, cosine_similarity
from pipeline.pose import PoseFactory
from pipeline.prompts import SCENE_PROMPTS, build_single_scene_prompt
from pipeline.scene import SceneConditionExtractor, resolve_generation_size, scene_name_from_path
from pipeline.utils import (
    ensure_dir,
    normalize_lighting,
    resolve_device,
    upscale_to_4k_vertical,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def _assert_cuda_ready() -> None:
    if torch.cuda.is_available():
        return

    torch_version = torch.__version__
    torch_cuda = torch.version.cuda
    driver_hint = "NVIDIA driver too old for installed PyTorch CUDA build."
    msg = (
        "CUDA is not available.\n"
        f"- torch version: {torch_version}\n"
        f"- torch CUDA build: {torch_cuda}\n"
        f"- platform: {platform.platform()}\n"
        f"- probable cause: {driver_hint}\n\n"
        "Fix by reinstalling a CUDA-compatible torch build in this venv:\n"
        "  pip uninstall -y torch torchvision torchaudio\n"
        "  pip install --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.8.0 torchvision==0.23.0\n"
        "Then reinstall project dependencies:\n"
        "  pip install -r requirements.txt\n"
    )
    raise RuntimeError(msg)


def main(selfie_path: str, output_dir: str, seed: int = 1234) -> None:
    _assert_cuda_ready()
    device = resolve_device()
    if device != "cuda":
        raise RuntimeError("CUDA GPU is required for production-grade SDXL + InstantID generation.")

    selfie_path_obj = Path(selfie_path)
    if not selfie_path_obj.is_absolute():
        selfie_path_obj = (PROJECT_ROOT / selfie_path_obj).resolve()

    output_path_obj = Path(output_dir)
    if not output_path_obj.is_absolute():
        output_path_obj = (PROJECT_ROOT / output_path_obj).resolve()

    output_root = ensure_dir(output_path_obj)
    selfie_image = Image.open(selfie_path_obj).convert("RGB")

    identity_extractor = InsightFaceExtractor(det_size=(640, 640))
    identity = identity_extractor.extract(selfie_image)

    pose_factory = PoseFactory(size=(1024, 1536))
    pose_maps = pose_factory.build_pose_map()

    config = GeneratorConfig(
        guidance_scale=7.5,
        num_inference_steps=35,
        identity_scale=1.2,
        pose_scale=0.45,
        image_width=1024,
        image_height=1536,
        use_depth_controlnet=False,
    )
    generator = InstantIDSceneGenerator(config=config, device=device)

    reference_result = None
    saved_paths: list[Path] = []
    for i, (scene, prompt) in enumerate(SCENE_PROMPTS.items()):
        out_path = output_root / f"{scene}.png"
        img = None
        identity_score = -1.0
        # Retry with stronger identity / weaker pose if identity drifts.
        attempt_settings = [(1.2, 0.45), (1.35, 0.3), (1.5, 0.2)]
        for attempt_idx, (id_scale, pose_scale) in enumerate(attempt_settings):
            img = generator.generate(
                prompt=prompt,
                identity=identity,
                pose_map=pose_maps[scene],
                seed=seed + i + (attempt_idx * 1000),
                output_path=str(out_path),
                reference_image=reference_result,
                identity_scale_override=id_scale,
                pose_scale_override=pose_scale,
            )
            try:
                gen_identity = identity_extractor.extract(img)
                identity_score = cosine_similarity(identity.embedding, gen_identity.embedding)
            except Exception:
                identity_score = -1.0
            if identity_score >= 0.35:
                break

        if img is None:
            raise RuntimeError(f"Failed to generate image for scene: {scene}")
        if reference_result is None:
            reference_result = img
        else:
            img = normalize_lighting(reference_result, img)

        # Final delivery format: 4K vertical full-body image.
        img_4k = upscale_to_4k_vertical(img, target_size=(2160, 3840))
        img_4k.save(out_path)

        saved_paths.append(out_path.resolve())
        print(f"[OK] Generated {scene}: {out_path.resolve()} | identity_score={identity_score:.3f}")

    print(
        f"[DONE] Saved {len(saved_paths)} images to {output_root.resolve()} "
        f"(examples: {saved_paths[0].name}, {saved_paths[-1].name})"
    )


def main_with_scene(selfie_path: str, scene_path: str, output_path: str, seed: int = 1234) -> None:
    _assert_cuda_ready()
    device = resolve_device()
    if device != "cuda":
        raise RuntimeError("CUDA GPU is required for production-grade SDXL + InstantID generation.")

    selfie_path_obj = Path(selfie_path)
    if not selfie_path_obj.is_absolute():
        selfie_path_obj = (PROJECT_ROOT / selfie_path_obj).resolve()

    scene_path_obj = Path(scene_path)
    if not scene_path_obj.is_absolute():
        scene_path_obj = (PROJECT_ROOT / scene_path_obj).resolve()

    output_path_obj = Path(output_path)
    if not output_path_obj.is_absolute():
        output_path_obj = (PROJECT_ROOT / output_path_obj).resolve()
    ensure_dir(output_path_obj.parent)

    selfie_image = Image.open(selfie_path_obj).convert("RGB")
    scene_image = Image.open(scene_path_obj).convert("RGB")

    identity_extractor = InsightFaceExtractor(det_size=(640, 640))
    identity = identity_extractor.extract(selfie_image)

    scene_extractor = SceneConditionExtractor(device=device)
    scene_w, scene_h = resolve_generation_size(scene_image, max_side=1536)
    resized_scene = scene_image.resize((scene_w, scene_h), Image.Resampling.LANCZOS)
    pose_map = scene_extractor.extract_pose_map(resized_scene).resize(
        (scene_w, scene_h), Image.Resampling.LANCZOS
    )
    depth_map = scene_extractor.extract_depth_map(resized_scene).resize(
        (scene_w, scene_h), Image.Resampling.LANCZOS
    )

    config = GeneratorConfig(
        guidance_scale=7.5,
        num_inference_steps=40,
        identity_scale=1.3,
        pose_scale=0.35,
        image_width=scene_w,
        image_height=scene_h,
        use_depth_controlnet=True,
    )
    generator = InstantIDSceneGenerator(config=config, device=device)

    scene_hint = scene_name_from_path(str(scene_path_obj))
    prompt = build_single_scene_prompt(scene_hint)
    generated = generator.generate(
        prompt=prompt,
        identity=identity,
        pose_map=pose_map,
        depth_map=depth_map,
        seed=seed,
        output_path=str(output_path_obj),
        identity_scale_override=1.3,
        pose_scale_override=0.35,
    )

    scored = identity_extractor.extract(generated)
    score = cosine_similarity(identity.embedding, scored.embedding)

    # Preserve original scene and composite generated person only.
    person_composited = scene_extractor.composite_generated_person(
        scene_image=resized_scene,
        generated_image=generated,
        pose_map=pose_map,
    )
    # Keep scene unchanged; only person region is blended in composite step.
    final_image = upscale_to_4k_vertical(person_composited, target_size=(2160, 3840))
    final_image.save(output_path_obj)
    print(f"[OK] Generated scene image: {output_path_obj.resolve()} | identity_score={score:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate 10 photorealistic scene images of the same person from one selfie."
    )
    parser.add_argument("--input", required=True, help="Path to selfie image.")
    parser.add_argument(
        "--output",
        default="outputs/generated_images",
        help="Output directory for generated images.",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Optional scene image path. If provided, runs selfie+scene single-image generation.",
    )
    parser.add_argument(
        "--scene-output",
        default="outputs/generated_images/scene_result.png",
        help="Output file for selfie+scene generation mode.",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Base random seed.")
    args = parser.parse_args()

    if args.scene:
        main_with_scene(
            selfie_path=args.input,
            scene_path=args.scene,
            output_path=args.scene_output,
            seed=args.seed,
        )
    else:
        main(selfie_path=args.input, output_dir=args.output, seed=args.seed)
