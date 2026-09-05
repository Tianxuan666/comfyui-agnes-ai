"""
Agnes Text-to-Image Node
========================
Generate images from text descriptions using Agnes AI image generation models.
Supports quality (1K/2K/4K) and aspect ratio selection.
"""

import torch

from ..api import (
    get_client,
    get_api_key,
    IMAGE_MODEL,
    AVAILABLE_IMAGE_MODELS,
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
        # Landscape or square: height = base, width scales up
        height = base
        width = base * w_ratio // h_ratio
    else:
        # Portrait: width = base, height scales up
        width = base
        height = base * h_ratio // w_ratio

    # Round to nearest 8 (common AI model alignment requirement)
    width = max(64, (width // 8) * 8)
    height = max(64, (height // 8) * 8)

    return f"{width}x{height}"


class AgnesTextToImage:
    """Agnes AI Text-to-Image node for ComfyUI."""

    CATEGORY = "Agnes AI"
    RETURN_TYPES = ("IMAGE", "STRING",)
    RETURN_NAMES = ("images", "resolution",)
    FUNCTION = "generate"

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
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "例如：群山上空的美丽日落...",
                    "tooltip": "要生成图片的文本描述",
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
                "n": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                    "tooltip": "要生成的图片数量（越多耗时越长）",
                }),
            },
        }

    def generate(
        self,
        api_key: str,
        prompt: str,
        model: str = IMAGE_MODEL,
        quality: str = "1K",
        aspect_ratio: str = "1:1",
        n: int = 1,
    ):
        if not prompt.strip():
            raise ValueError("Prompt is empty. Please provide an image description.")

        # Runtime fallback: try config file if widget value is empty
        if not api_key.strip():
            api_key = get_api_key("image")
        if not api_key.strip():
            raise ValueError("API key is required.")

        size = compute_size(quality, aspect_ratio)

        client = get_client("image", api_key)
        pil_images = client.generate_image(
            prompt=prompt.strip(),
            mode="text2img",
            size=size,
            n=n,
            model=model,
        )

        if not pil_images:
            raise RuntimeError("No images were generated. Check your prompt and try again.")

        # Convert to ComfyUI tensor batch
        tensors = [pil_to_tensor(img) for img in pil_images]
        batch = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)

        return (batch, size)
