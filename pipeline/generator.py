from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, Optional
import urllib.request

# Must be set before any huggingface_hub/diffusers import.
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    DiffusionPipeline,
)
from diffusers.models.controlnets.multicontrolnet import MultiControlNetModel
from huggingface_hub import hf_hub_download
from PIL import Image

from pipeline.identity import IdentityFeatures
from pipeline.prompts import NEGATIVE_PROMPT
from pipeline.utils import torch_dtype_from_device


@dataclass
class GeneratorConfig:
    base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    instantid_controlnet_id: str = "InstantX/InstantID"
    instantid_controlnet_subfolder: str = "ControlNetModel"
    openpose_controlnet_id: str = "xinsir/controlnet-openpose-sdxl-1.0"
    openpose_controlnet_fallback_id: str = "lllyasviel/control_v11p_sd15_openpose"
    instantid_repo: str = "InstantX/InstantID"
    instantid_pipeline_file: str = "pipeline_stable_diffusion_xl_instantid.py"
    instantid_pipeline_fallback_url: str = (
        "https://raw.githubusercontent.com/InstantID/InstantID/main/"
        "pipeline_stable_diffusion_xl_instantid.py"
    )
    instantid_adapter_file: str = "ip-adapter.bin"
    guidance_scale: float = 7.5
    num_inference_steps: int = 35
    identity_scale: float = 1.2
    pose_scale: float = 0.45
    image_width: int = 1024
    image_height: int = 1536
    use_depth_controlnet: bool = True
    depth_controlnet_id: str = "diffusers/controlnet-depth-sdxl-1.0"


class InstantIDSceneGenerator:
    def __init__(self, config: Optional[GeneratorConfig] = None, device: str = "cuda") -> None:
        self.config = config or GeneratorConfig()
        self.device = device
        self.dtype = torch_dtype_from_device(device)
        self.pipe = self._build_pipeline()

    def _download_instantid_artifacts(self) -> tuple[str, str]:
        # Some runtime environments set this globally, but package may be absent.
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

        try:
            pipeline_path = hf_hub_download(
                repo_id=self.config.instantid_repo,
                filename=self.config.instantid_pipeline_file,
            )
        except Exception:
            # InstantID custom pipeline lives in GitHub (not always in HF repo files).
            local_pipeline = Path("models") / self.config.instantid_pipeline_file
            local_pipeline.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(
                self.config.instantid_pipeline_fallback_url,
                str(local_pipeline),
            )
            pipeline_path = str(local_pipeline.resolve())

        # Keep pipeline compatible with modern diffusers versions.
        self._patch_custom_pipeline_imports(Path(pipeline_path))

        adapter_path = hf_hub_download(
            repo_id=self.config.instantid_repo,
            filename=self.config.instantid_adapter_file,
        )
        return pipeline_path, adapter_path

    @staticmethod
    def _patch_custom_pipeline_imports(pipeline_file: Path) -> None:
        if not pipeline_file.exists():
            return

        content = pipeline_file.read_text(encoding="utf-8")
        old_import = "from diffusers.pipelines.controlnet.multicontrolnet import MultiControlNetModel"
        new_import = "from diffusers.models.controlnets.multicontrolnet import MultiControlNetModel"
        if old_import in content:
            content = content.replace(old_import, new_import)
            pipeline_file.write_text(content, encoding="utf-8")

    def _load_openpose_controlnet(self) -> ControlNetModel:
        try:
            return ControlNetModel.from_pretrained(
                self.config.openpose_controlnet_id,
                torch_dtype=self.dtype,
                use_safetensors=True,
            )
        except Exception:
            # Fallback to requested SD1.5 OpenPose model if SDXL variant is unavailable.
            return ControlNetModel.from_pretrained(
                self.config.openpose_controlnet_fallback_id,
                torch_dtype=self.dtype,
                use_safetensors=False,
            )

    def _build_pipeline(self):
        pipeline_path, adapter_path = self._download_instantid_artifacts()

        instantid_controlnet = ControlNetModel.from_pretrained(
            self.config.instantid_controlnet_id,
            subfolder=self.config.instantid_controlnet_subfolder,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )
        openpose_controlnet = self._load_openpose_controlnet()

        controlnets = [instantid_controlnet, openpose_controlnet]
        if self.config.use_depth_controlnet:
            depth_controlnet = ControlNetModel.from_pretrained(
                self.config.depth_controlnet_id,
                torch_dtype=self.dtype,
                use_safetensors=True,
            )
            controlnets.append(depth_controlnet)

        combined_controlnet = MultiControlNetModel(controlnets)

        pipe = DiffusionPipeline.from_pretrained(
            self.config.base_model_id,
            custom_pipeline=pipeline_path,
            controlnet=combined_controlnet,
            torch_dtype=self.dtype,
            variant="fp16" if self.dtype == torch.float16 else None,
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.to(self.device)

        # Method is defined by InstantID custom pipeline.
        pipe.load_ip_adapter_instantid(adapter_path)
        pipe.set_ip_adapter_scale(self.config.identity_scale)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
        if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
        return pipe

    def generate(
        self,
        prompt: str,
        identity: IdentityFeatures,
        pose_map: Image.Image,
        seed: int,
        output_path: str,
        reference_image: Optional[Image.Image] = None,
        depth_map: Optional[Image.Image] = None,
        identity_scale_override: Optional[float] = None,
        pose_scale_override: Optional[float] = None,
    ) -> Image.Image:
        gen = torch.Generator(device=self.device).manual_seed(seed)

        identity_scale = (
            identity_scale_override if identity_scale_override is not None else self.config.identity_scale
        )
        pose_scale = pose_scale_override if pose_scale_override is not None else self.config.pose_scale

        control_images = [identity.face_kps_image, pose_map]
        control_scales = [identity_scale, pose_scale]
        if self.config.use_depth_controlnet and depth_map is not None:
            control_images.append(depth_map)
            control_scales.append(0.55)

        image = self.pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=control_images,
            image_embeds=np.expand_dims(identity.embedding, axis=0),
            ip_adapter_scale=identity_scale,
            controlnet_conditioning_scale=control_scales,
            guidance_scale=self.config.guidance_scale,
            num_inference_steps=self.config.num_inference_steps,
            generator=gen,
            height=self.config.image_height,
            width=self.config.image_width,
        ).images[0]

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)
        return image
