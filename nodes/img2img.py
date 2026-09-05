"""
Agnes Image-to-Image Node
=========================
Edit or transform images using Agnes AI image generation models.
Supports multi-image input - multiple reference images can be provided
to guide the generation process.
Supports quality (1K/2K/4K) and aspect ratio selection.
"""

import torch

from ..api import (
    get_client,
    get_api_key,
    IMAGE_MODEL,
    AVAILABLE_IMAGE_MODELS,
    tensor_to_pil,
    pil_to_tensor,
    get_available_models,
    get_model_default,
)

# Quality → short-side pixels
QUALITY_MAP = {
    "1K": 1024,
    "2K": 2048,
    "4K": 4096,
}

# Supported aspect ratios (width:height)
ASPECT_RATIOS = [
    "1:1",
    "2:3",
    "3:4",
    "4:5",
    "9:16",
    "9:21",
    "3:2",
    "4:3",
    "5:4",
    "16:9",
    "21:9",
]


def compute_size(quality: str, aspect_ratio: str) -> str:
    """
    Compute a WxH pixel size string from quality level and aspect ratio.

    quality: "1K" / "2K" / "4K" — determines the short-side pixel count.
    aspect_ratio: "W:H" — e.g. "16:9", "2:3".

    Returns: e.g. "1792x1024"
    """
    base = QUALITY_MAP.get(quality, 1024)
    w_ratio, h_ratio = map(int, aspect_ratio.split(":"))

    if w_ratio >= h_ratio:
        height = base
        width = base * w_ratio // h_ratio
    else:
        width = base
        height = base * h_ratio // w_ratio

    width = max(64, (width // 8) * 8)
    height = max(64, (height // 8) * 8)

    return f"{width}x{height}"


class AgnesImageToImage:
    """Agnes AI Image-to-Image (Image Editing) node for ComfyUI."""

    CATEGORY = "Agnes AI"
    RETURN_TYPES = ("IMAGE", "STRING",)
    RETURN_NAMES = ("images", "resolution",)
    FUNCTION = "edit"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "placeholder": "请输入 Agnes AI API Key",
                    "tooltip": "图片专用 API Key（可留空，自动读取配置节点里的图片 Key / 通用 Key）",
                }),
                "image": ("IMAGE", {
                    "tooltip": "用于编辑的主参考图片",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "例如：把它改成水彩画风格...",
                    "tooltip": "想要的图像转换描述",
                }),
                "model": (get_available_models("image"), {
                    "default": get_model_default("image"),
                    "tooltip": "图片生成模型",
                }),
                "quality": (["1K", "2K", "4K"], {
                    "default": "1K",
                    "tooltip": "图片质量 / 短边分辨率。1K=1024px，2K=2048px，4K=4096px",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {
                    "default": "1:1",
                    "tooltip": "输出宽高比（宽:高）。例如 16:9 横屏，2:3 竖屏",
                }),
                "strength": ("FLOAT", {
                    "default": 0.75,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "相对原图的变化幅度（越高越有创作空间）",
                }),
                "n": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                    "tooltip": "要生成的图片数量",
                }),
            },
            "optional": {
                "reference_image_2": ("IMAGE", {
                    "tooltip": "额外参考图（多图输入）",
                }),
                "reference_image_3": ("IMAGE", {
                    "tooltip": "额外参考图（多图输入）",
                }),
                "reference_image_4": ("IMAGE", {
                    "tooltip": "额外参考图（多图输入）",
                }),
            },
        }

    def edit(
        self,
        api_key: str,
        image,
        prompt: str,
        model: str = IMAGE_MODEL,
        quality: str = "1K",
        aspect_ratio: str = "1:1",
        strength: float = 0.75,
        n: int = 1,
        reference_image_2=None,
        reference_image_3=None,
        reference_image_4=None,
    ):
        # Runtime fallback: try config file if widget value is empty
        if not api_key.strip():
            api_key = get_api_key("image")
        if not api_key.strip():
            raise ValueError("API key is required.")
        if not prompt.strip():
            raise ValueError("Prompt is empty.")

        size = compute_size(quality, aspect_ratio)

        # Collect all reference images
        ref_imgs = [tensor_to_pil(image)]

        for ref in [reference_image_2, reference_image_3, reference_image_4]:
            if ref is not None:
                ref_imgs.append(tensor_to_pil(ref))

        # Inject strength into prompt if needed
        full_prompt = prompt.strip()
        if strength < 1.0:
            full_prompt = (
                f"{full_prompt}\n"
                f"[Guidance: transformation strength = {strength:.0%}. "
                f"Lower strength means stay closer to the original.]"
            )

        client = get_client("image", api_key)
        pil_images = client.generate_image(
            prompt=full_prompt,
            mode="img2img",
            reference_images=ref_imgs,
            size=size,
            n=n,
            model=model,
        )

        if not pil_images:
            raise RuntimeError("No images were generated. Check your inputs and try again.")

        # Convert to ComfyUI tensor batch
        tensors = [pil_to_tensor(img) for img in pil_images]
        batch = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)

        return (batch, size)
