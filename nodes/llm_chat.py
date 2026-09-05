"""
Agnes LLM Chat Node
===================
Enables text-based conversation with Agnes AI's LLM (agnes-2.0-flash).
Supports multi-turn dialogue via optional system prompt and conversation history.
"""

from typing import Any, Dict, Tuple

from ..api import get_client, get_api_key, get_available_models, get_model_default, CHAT_MODEL


class AgnesLLMChat:
    """Agnes AI LLM Chat node for ComfyUI."""

    CATEGORY = "Agnes AI"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("response",)
    FUNCTION = "chat"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "placeholder": "请输入 Agnes AI API Key",
                    "tooltip": "聊天专用 API Key（可留空，自动读取配置节点里的通用 / 聊天 Key）",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "请输入你的消息...",
                    "tooltip": "发送给 Agnes LLM 的用户消息",
                }),
                "model": (get_available_models("chat"), {
                    "default": get_model_default("chat"),
                    "tooltip": "要使用的 Agnes 对话模型",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "采样温度，越高越有创造性",
                }),
                "max_tokens": ("INT", {
                    "default": 4096,
                    "min": 1,
                    "max": 32768,
                    "step": 1,
                    "tooltip": "回复的最大 token 数",
                }),
            },
            "optional": {
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "可选系统提示词...",
                    "tooltip": "用于设定 AI 行为或角色的系统提示词",
                }),
            },
        }

    def chat(
        self,
        api_key: str,
        prompt: str,
        model: str = CHAT_MODEL,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system_prompt: str = "",
    ) -> Tuple[str]:
        if not prompt.strip():
            return ("[Error: Prompt is empty]",)

        # Runtime fallback: try config file if widget value is empty
        if not api_key.strip():
            api_key = get_api_key("chat")
        if not api_key.strip():
            return ("[Error: API key is required. Get a free key at https://platform.agnes-ai.com/]",)

        try:
            client = get_client("chat", api_key)
            messages = []
            if system_prompt.strip():
                messages.append({"role": "system", "content": system_prompt.strip()})
            messages.append({"role": "user", "content": prompt})

            response = client.chat(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (response,)
        except Exception as e:
            return (f"[Error] {str(e)}",)
