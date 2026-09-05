"""
Agnes Image Reverse Prompt Node
===============================
Analyzes an input image and generates a detailed AI image generation prompt
that describes the image. Uses Agnes-2.0-Flash vision capability.
"""

from typing import Tuple

from ..api import get_client, get_api_key, get_available_models, get_model_default, CHAT_MODEL, tensor_to_pil


class AgnesImageReverse:
    """Agnes AI Image Reverse Prompt node - generates prompts from images."""

    CATEGORY = "Agnes AI"
    RETURN_TYPES = ("STRING", "STRING",)
    RETURN_NAMES = ("prompt", "brief_prompt",)
    FUNCTION = "reverse"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "placeholder": "请输入 Agnes AI API Key",
                    "tooltip": "聊天专用 API Key（可留空，自动读取配置）",
                }),
                "image": ("IMAGE", {
                    "tooltip": "用于分析并生成提示词的输入图片",
                }),
                "model": (get_available_models("chat"), {
                    "default": get_model_default("chat"),
                    "tooltip": "用于图片分析的视觉模型",
                }),
            },
        }

    def reverse(self, api_key: str, image, model: str = CHAT_MODEL) -> Tuple[str, str]:
        # Runtime fallback: try config file if widget value is empty
        if not api_key.strip():
            api_key = get_api_key("chat")
        if not api_key.strip():
            err = "[Error: API key is required]"
            return (err, err)

        try:
            # Convert ComfyUI tensor to PIL
            pil_img = tensor_to_pil(image)

            client = get_client("chat", api_key)

            # Generate detailed prompt
            detailed = client.reverse_prompt(pil_img, model=model, detail="detailed")

            # Generate brief prompt
            brief = client.reverse_prompt(pil_img, model=model, detail="brief")

            return (detailed, brief)
        except Exception as e:
            err = f"[Error] {str(e)}"
            return (err, err)
