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


# 官方推荐：size 档位 + ratio 宽高比配合使用（而非历史精确尺寸）
QUALITY_MAP = {
    "1K": 1024,
    "2K": 2048,
    "3K": 3072,
    "4K": 4096,
}

# 官方支持的全部宽高比（agnes-image-2.5-flash 文档）
ASPECT_RATIOS = [
    "1:1",
    "2:3",
    "3:4",
    "4:3",
    "3:2",
    "9:16",
    "16:9",
    "21:9",
]

# 官方输出尺寸参考表（档位 × 宽高比 → 像素）。
# 表格有值的用官方值；16:9/3:2/21:9 未列表，按 9:16/2:3 的横置推导
# （文档示例确认 16:9 的 1K 输出为 1312x736）
SIZE_TABLE = {
    "1:1":  {"1K": "1024x1024", "2K": "2048x2048", "3K": "3072x3072", "4K": "4096x4096"},
    "3:4":  {"1K": "864x1152",  "2K": "1728x2304", "3K": "2592x3456", "4K": "3456x4608"},
    "4:3":  {"1K": "1152x864",  "2K": "2304x1728", "3K": "3456x2592", "4K": "4608x3456"},
    "9:16": {"1K": "736x1312",  "2K": "1472x2624", "3K": "2208x3936", "4K": "2944x5248"},
    "2:3":  {"1K": "832x1248",  "2K": "1664x2496", "3K": "2496x3744", "4K": "3328x4992"},
    "16:9": {"1K": "1312x736",  "2K": "2624x1472", "3K": "3936x2208", "4K": "5248x2944"},
    "3:2":  {"1K": "1248x832",  "2K": "2496x1664", "3K": "3744x2496", "4K": "4992x3328"},
    "21:9": {"1K": "1712x736",  "2K": "3424x1472", "3K": "5136x2208", "4K": "6848x2944"},
}

# 与官方一致的画幅名（video 用，官方 6 个）
VIDEO_ASPECT_RATIOS = ["16:9", "21:9", "4:3", "1:1", "3:4", "9:16"]


def compute_size(quality: str, aspect_ratio: str) -> str:
    """查官方尺寸表，返回该档位+宽高比对应的输出像素（如 "1312x736"）。"""
    row = SIZE_TABLE.get(aspect_ratio)
    if row and row.get(quality):
        return row[quality]
    base = QUALITY_MAP.get(quality, 1024)
    w_ratio, h_ratio = map(int, aspect_ratio.split(":"))
    width = max(64, (base * w_ratio // h_ratio) // 8 * 8)
    height = max(64, (base * h_ratio // w_ratio) // 8 * 8)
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
                "quality": (["1K", "2K", "3K", "4K"], {
                    "default": "1K",
                    "tooltip": "图片分辨率档位（与宽高比配合）。1K/2K/3K/4K，当前全部免费。\n注意：官方不原生支持 1920x1080 等精确尺寸，会被标准化（如 16:9 的 1K 输出为 1312x736）；如需 1080p 素材请用 2K + 16:9 生成后再裁剪",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {
                    "default": "1:1",
                    "tooltip": "输出宽高比（官方支持 8 种：1:1、2:3、3:4、4:3、3:2、9:16、16:9、21:9）",
                }),
                "n": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                    "tooltip": "要生成的图片数量（越多耗时越长）",
                }),
                "output_format": (["url", "b64_json"], {
                    "default": "url",
                    "tooltip": "官方输出格式：\nurl - 返回图片 URL 后下载（默认，兼容性最好）\nb64_json - 直接返回 Base64 解码（更快更稳，不依赖 URL 下载）",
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
        output_format: str = "url",
    ):
        if not prompt.strip():
            raise ValueError("Prompt is empty. Please provide an image description.")

        # Runtime fallback: try config file if widget value is empty
        if not api_key.strip():
            api_key = get_api_key("image")
        if not api_key.strip():
            raise ValueError("API key is required.")

        # 官方推荐：size 用档位（1K/2K/3K/4K）+ ratio 配合，输出尺寸可预期
        display_size = compute_size(quality, aspect_ratio)

        client = get_client("image", api_key)
        pil_images = client.generate_image(
            prompt=prompt.strip(),
            mode="text2img",
            size=quality,
            ratio=aspect_ratio,
            n=n,
            model=model,
            response_format=output_format,
        )

        if not pil_images:
            raise RuntimeError("No images were generated. Check your prompt and try again.")

        # Convert to ComfyUI tensor batch
        tensors = [pil_to_tensor(img) for img in pil_images]
        batch = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)

        return (batch, display_size)
