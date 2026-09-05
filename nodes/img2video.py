"""
Agnes Image-to-Video Node
=========================
Generate videos from still images using Agnes AI video generation models.
Supports multi-image input for keyframe-based animation.
Uses async API with polling - can take several minutes.

Supports quality (1K/2K) and aspect ratio selection.

Output: Saves MP4 to ComfyUI's output/agnes_videos/ directory so users can
preview and download from the web UI.
"""

import os
from typing import Tuple

from ..api import (
    get_client,
    get_api_key,
    VIDEO_MODEL,
    AVAILABLE_VIDEO_MODELS,
    DEFAULT_VIDEO_FRAMES,
    DEFAULT_VIDEO_FPS,
    tensor_to_pil,
    get_available_models,
    get_model_default,
    audio_tensor_to_base64_uri,
)

# Quality → short-side pixels
QUALITY_MAP = {
    "1K": 1024,
    "2K": 2048,
}

# Supported aspect ratios (width:height)
ASPECT_RATIOS = [
    "16:9",
    "21:9",
    "4:3",
    "1:1",
    "3:4",
    "9:16",
]

TARGET_DURATION_PRESETS = {
    "custom": None,
    "约 3 秒": (81, 24),
    "约 5 秒": (121, 24),
    "约 10 秒": (241, 24),
    "约 18 秒": (441, 24),
}

# Try to get ComfyUI's output directory (available inside ComfyUI runtime).
_COMFYUI_OUTPUT_DIR = None


def compute_size(quality: str, aspect_ratio: str) -> str:
    """Compute a WxH pixel size string from quality level and aspect ratio."""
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


def _get_output_dir() -> str:
    """Get ComfyUI's output directory for saving video files."""
    global _COMFYUI_OUTPUT_DIR
    if _COMFYUI_OUTPUT_DIR is not None:
        return _COMFYUI_OUTPUT_DIR

    try:
        from folder_paths import get_output_directory
        base = get_output_directory()
    except ImportError:
        base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")

    _COMFYUI_OUTPUT_DIR = os.path.join(base, "agnes_videos")
    return _COMFYUI_OUTPUT_DIR


# Detect video output type (priority: comfy_api VIDEO > VHS > STRING).
_VIDEO_OUTPUT_TYPE = "STRING"
_VIDEO_MODE = "string"  # "comfy_api" | "vhs" | "string"

# 1. Try native VIDEO type from comfy_api (ships with ComfyUI v1.7+)
try:
    from comfy_api.latest import InputImpl as _ApiInput
    if hasattr(_ApiInput, "VideoFromFile"):
        _VIDEO_OUTPUT_TYPE = "VIDEO"
        _VIDEO_MODE = "comfy_api"
except Exception:
    pass

# 2. Fallback to VHS_VIDEOINFO
if _VIDEO_MODE == "string":
    try:
        import nodes as _comfy_nodes
        if hasattr(_comfy_nodes, "NODE_CLASS_MAPPINGS"):
            if "VHS_VIDEOINFO" in str(_comfy_nodes.NODE_CLASS_MAPPINGS):
                _VIDEO_OUTPUT_TYPE = "VHS_VIDEOINFO"
                _VIDEO_MODE = "vhs"
    except Exception:
        pass


class AgnesImageToVideo:
    """Agnes AI Image-to-Video node for ComfyUI."""

    CATEGORY = "Agnes AI"
    RETURN_TYPES = (_VIDEO_OUTPUT_TYPE, "STRING",)
    RETURN_NAMES = ("video", "resolution",)
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "placeholder": "请输入 Agnes AI API Key",
                    "tooltip": "视频专用 API Key（可留空，自动读取配置节点里的视频 Key / 通用 Key）",
                }),
                "image": ("IMAGE", {
                    "tooltip": "要动起来的首帧输入图片",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "例如：镜头缓慢平移，画面轻柔运动...",
                    "tooltip": "要生成的动画或运动描述",
                }),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "例如：低质量，模糊，变形...",
                    "tooltip": "可选负向提示词，用于避免不想要的内容",
                }),
                "model": (get_available_models("video"), {
                    "default": get_model_default("video"),
                    "tooltip": "视频生成模型",
                }),
                "quality": (["1K", "2K"], {
                    "default": "1K",
                    "tooltip": "视频质量 / 短边分辨率。1K=1024px，2K=2048px",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {
                    "default": "16:9",
                    "tooltip": "输出宽高比（宽:高）。例如 16:9 横屏，9:16 竖屏",
                }),
                "keyframes_mode": (["normal", "keyframes"], {
                    "default": "normal",
                    "tooltip": "关键帧模式，用于多图过渡或关键帧动画",
                }),
                "target_duration": (list(TARGET_DURATION_PRESETS.keys()), {
                    "default": "约 5 秒",
                    "tooltip": "快速时长预设。选择 custom 可手动控制帧数和帧率",
                }),
                "num_frames": ("INT", {
                    "default": DEFAULT_VIDEO_FRAMES,
                    "min": 9,
                    "max": 441,
                    "step": 8,
                    "tooltip": "视频帧数（必须满足 8n+1）。121≈24fps 下 5 秒",
                }),
                "frame_rate": ("INT", {
                    "default": DEFAULT_VIDEO_FPS,
                    "min": 1,
                    "max": 60,
                    "step": 1,
                    "tooltip": "帧率，单位 fps",
                }),
                "num_inference_steps": ("INT", {
                    "default": 20,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "tooltip": "视频生成推理步数",
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2147483647,
                    "step": 1,
                    "tooltip": "随机种子（0 表示随机）。设置后可复现结果。",
                }),
                "max_wait_seconds": ("INT", {
                    "default": 600,
                    "min": 60,
                    "max": 3600,
                    "step": 30,
                    "tooltip": "等待视频生成的最长时间（秒）",
                }),
            },
            "optional": {
                "end_frame_image": ("IMAGE", {
                    "tooltip": "可选第二张参考图 / 过渡结束帧",
                }),
                "reference_image_3": ("IMAGE", {
                    "tooltip": "可选第三张参考图，用于多图引导",
                }),
                "reference_image_4": ("IMAGE", {
                    "tooltip": "可选第四张参考图，用于多图引导",
                }),
                "audio": ("AUDIO", {
                    "tooltip": "音频参考（reference 模式）。从 LoadAudio / VHS LoadAudio 接入，\n模型将参考音频的节奏/风格。提供音频时自动使用 reference 模式（官方规则：keyframe 不允许 audios）。",
                }),
            },
        }

    def generate(
        self,
        api_key: str,
        image,
        prompt: str,
        negative_prompt: str = "",
        model: str = VIDEO_MODEL,
        quality: str = "1K",
        aspect_ratio: str = "16:9",
        keyframes_mode: str = "normal",
        target_duration: str = "约 5 秒",
        num_frames: int = DEFAULT_VIDEO_FRAMES,
        frame_rate: int = DEFAULT_VIDEO_FPS,
        num_inference_steps: int = 20,
        seed: int = 0,
        max_wait_seconds: int = 600,
        end_frame_image=None,
        reference_image_3=None,
        reference_image_4=None,
        audio=None,
    ) -> Tuple:
        # Runtime fallback: try config file if widget value is empty
        if not api_key.strip():
            api_key = get_api_key("video")
        if not api_key.strip():
            return _error("API key is required")
        if not prompt.strip():
            return _error("Prompt is empty")

        preset = TARGET_DURATION_PRESETS.get(target_duration)
        if preset is not None:
            num_frames, frame_rate = preset

        size = compute_size(quality, aspect_ratio)
        output_dir = _get_output_dir()

        try:
            # Collect reference images
            ref_imgs = [tensor_to_pil(image)]
            if end_frame_image is not None:
                ref_imgs.append(tensor_to_pil(end_frame_image))
            if reference_image_3 is not None:
                ref_imgs.append(tensor_to_pil(reference_image_3))
            if reference_image_4 is not None:
                ref_imgs.append(tensor_to_pil(reference_image_4))

            # 音频参考：ComfyUI AUDIO → wav data URI；提供音频时官方规则要求 reference 模式
            audio_uris = None
            if audio is not None:
                uri = audio_tensor_to_base64_uri(audio)
                if uri:
                    audio_uris = [uri]
            effective_mode = "keyframes" if (keyframes_mode == "keyframes" and not audio_uris) else None

            client = get_client("video", api_key)
            video_path = client.generate_video(
                prompt=prompt.strip(),
                mode="img2video",
                reference_images=ref_imgs,
                model=model,
                negative_prompt=negative_prompt,
                extra_body_mode=effective_mode,
                num_frames=num_frames,
                frame_rate=frame_rate,
                num_inference_steps=num_inference_steps,
                seed=seed if seed > 0 else None,
                size=size,
                quality=quality,
                aspect_ratio=aspect_ratio,
                max_wait=max_wait_seconds,
                output_dir=output_dir,
                audios=audio_uris,
            )

            if video_path:
                return _make_result(video_path, size)
            return _error("No video returned", size)

        except Exception as e:
            return _error(str(e), size)


# ---- Result builders (shared) ----

def _make_result(video_path: str, size: str) -> Tuple:
    """Build a (video_output, resolution) tuple based on available output type."""
    filename = os.path.basename(video_path)

    if _VIDEO_MODE == "comfy_api":
        video_output = _ApiInput.VideoFromFile(video_path)
        return (video_output, size)

    if _VIDEO_MODE == "vhs":
        return ({"filename": filename, "subfolder": "agnes_videos", "type": "output"}, size)

    return (video_path, size)


def _error(msg: str, size: str = "") -> Tuple:
    """Build an error. Raises in comfy_api VIDEO mode (string would crash SaveVideo)."""
    text = f"[Error] {msg}"
    if _VIDEO_MODE == "comfy_api":
        raise RuntimeError(text)
    if _VIDEO_MODE == "vhs":
        return ({"filename": "", "subfolder": "", "type": "output"}, text)
    return (text, text) if not size else (text, size)
