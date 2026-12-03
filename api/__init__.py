"""
Agnes AI API Client
==================
Wrapper for all Agnes AI API endpoints.

Endpoints:
- Chat Completions:  POST {base}/chat/completions
- Image Generation:  POST {base}/images/generations
- Model List:        GET  {base}/models
- Video Generation:  POST {base}/videos (submit), GET {root}/agnesapi?video_id=... (poll result)

Supported Models (defaults, can be changed per node / via /v1/models list):
- agnes-2.5-flash          : LLM chat / vision
- agnes-image-2.5-flash    : Text-to-image, image-to-image
- agnes-video-2.5-flash    : Text-to-video, image-to-video (seconds / 720P style)
- agnes-video-v2.0         : legacy video (num_frames / width-height style)

Multi-key support:
- chat_api_key  : used by LLM chat / image reverse nodes
- image_api_key : used by image generation nodes
- video_api_key : used by video generation nodes
- api_key       : general fallback (also env AGNES_API_KEY)
- base_url      : custom API endpoint (also env AGNES_API_BASE)
"""

import base64
import json
import os
import re
import time
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from PIL import Image

# torch / numpy are only needed inside ComfyUI (tensor conversions).
# Lazy-import them to allow the API module to be tested standalone.
_torch = None
_np = None

def _get_torch():
    global _torch
    if _torch is None:
        import torch as _t
        _torch = _t
    return _torch

def _get_np():
    global _np
    if _np is None:
        import numpy as _n
        _np = _n
    return _np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL = "https://apihub.agnes-ai.com/v1"

CHAT_MODEL = "agnes-2.5-flash"
IMAGE_MODEL = "agnes-image-2.5-flash"
VIDEO_MODEL = "agnes-video-2.5-flash"
LEGACY_VIDEO_MODEL = "agnes-video-v2.0"

DEFAULT_SIZE = "1024x1024"
DEFAULT_VIDEO_FRAMES = 121
DEFAULT_VIDEO_FPS = 24
VIDEO_TIMEOUT = 600  # video generation can take 2-5 minutes

# 网关类型缓存：base_url -> "official" / "newapi"（NewAPI 反代：无 video_id，
# 任务查询 GET /v1/videos/{id}，下载 GET /v1/videos/{id}/content）
_GATEWAY_CACHE: Dict[str, str] = {}


def _newapi_slim_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """NewAPI 兼容精简：只保留官方 2.5/NewAPI 共有字段（去掉 NewAPI 拒收的 size/seconds/n/seed 等）。"""
    keep = ("model", "prompt", "mode", "aspect_ratio", "images",
            "first_frame", "last_frame", "audios")
    return {k: v for k, v in payload.items() if k in keep and v}


def _extract_video_url(status_data: Dict[str, Any]) -> Optional[str]:
    """官方模式：从任务查询响应中提取视频下载 URL（兼容多字段/多层级）。"""
    video_url = None
    for key in ("video_url", "url", "output_url", "download_url", "remixed_from_video_id"):
        val = status_data.get(key)
        if val and isinstance(val, str) and val.startswith("http"):
            video_url = val
            break
    if not video_url:
        for item in status_data.get("data", []):
            for key in ("url", "video_url"):
                val = item.get(key)
                if val and isinstance(val, str) and val.startswith("http"):
                    video_url = val
                    break
            if video_url:
                break
    if not video_url:
        meta = status_data.get("metadata")
        if isinstance(meta, dict):
            mv = meta.get("url")
            if mv and isinstance(mv, str) and mv.startswith("http"):
                video_url = mv
    if not video_url:
        for sub in ("result", "output"):
            obj = status_data.get(sub, {})
            if isinstance(obj, dict):
                for key in ("video_url", "url"):
                    val = obj.get(key)
                    if val and isinstance(val, str) and val.startswith("http"):
                        video_url = val
                        break
            if video_url:
                break
    return video_url

# Purpose → config key prefix
PURPOSE_KEYS = {
    "chat": "chat_api_key",
    "image": "image_api_key",
    "video": "video_api_key",
}

DEFAULT_MODELS = {
    "chat": [CHAT_MODEL, "agnes-2.0-flash"],
    "image": [IMAGE_MODEL, "agnes-image-2.1-flash", "agnes-image-2.0-flash"],
    "video": [VIDEO_MODEL, LEGACY_VIDEO_MODEL, "agnes-video-2.5"],
}

# quality → 2.5 style size token
# video-2.5 官方档位：720P / 1080P / 1K / 2K（无 960P）；2K 宽高为对应 720P 的 2 倍
V25_SIZE_MAP = {"1K": "720P", "2K": "1080P", "4K": "2K"}

# aspect ratios unsupported by 2.5-style video API → nearest supported
V25_ASPECT_FIX = {
    "2:3": "3:4",
    "4:5": "3:4",
    "3:2": "4:3",
    "5:4": "4:3",
    "9:21": "21:9",
}

MIME_MAP = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
}


def audio_tensor_to_base64_uri(audio_dict: dict, sample_rate: int = 16000) -> Optional[str]:
    """
    Convert a ComfyUI AUDIO dict (waveform tensor [B, C, L], sample_rate)
    to a wav data URI — used for Agnes video 'audios' reference input.
    """
    import wave as _wave
    np = _get_np()
    wf = audio_dict.get("waveform") if isinstance(audio_dict, dict) else None
    if wf is None:
        return None
    arr = wf[0].cpu().numpy()  # [C, L]（取第一批）
    if arr.ndim == 1:
        arr = arr[None, :]  # [L] -> [1, L]
    channels = arr.shape[0]
    if arr.dtype != np.int16:
        arr = np.clip(arr.astype(np.float32) * 32767.0, -32768, 32767).astype(np.int16)
    sr = int(audio_dict.get("sample_rate") or sample_rate)
    buf = BytesIO()
    with _wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(arr.T.astype("<i2").tobytes())  # [L, C] 交织帧
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def tensor_to_pil(tensor) -> Image.Image:
    """
    Convert a ComfyUI IMAGE tensor [B, H, W, C] (float32, 0..1) to a PIL Image.
    Returns the first image in the batch.
    """
    np = _get_np()
    # Take first image: [H, W, C]
    img = tensor[0].cpu().numpy()
    img = (img * 255).astype(np.uint8)
    return Image.fromarray(img)


def pil_to_tensor(pil_img: Image.Image):
    """Convert a PIL Image to a ComfyUI IMAGE tensor [1, H, W, C] float32."""
    torch = _get_torch()
    np = _get_np()
    img = np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(img).unsqueeze(0)


def pil_to_base64_uri(pil_img: Image.Image, fmt: str = "png") -> str:
    """Convert a PIL Image to a base64 data URI string."""
    buf = BytesIO()
    pil_img.save(buf, format=fmt.upper())
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    # Safety: ensure padding is correct (b64encode already pads, but belt-and-suspenders)
    pad = len(b64) % 4
    if pad:
        b64 += "=" * (4 - pad)
    mime = MIME_MAP.get(fmt.lower(), "image/png")
    return f"data:{mime};base64,{b64}"


def pil_to_base64_raw(pil_img: Image.Image, fmt: str = "png") -> str:
    """Convert a PIL Image to raw base64 string (no data URI prefix)."""
    buf = BytesIO()
    pil_img.save(buf, format=fmt.upper())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    pad = len(b64) % 4
    if pad:
        b64 += "=" * (4 - pad)
    return b64


def download_url_to_pil(url: str, timeout: int = 120) -> Optional[Image.Image]:
    """Download an image from a URL and return as PIL Image."""
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            return Image.open(BytesIO(resp.content)).convert("RGB")
    except Exception:
        pass
    return None


def download_url_to_bytes(url: str, timeout: int = 120) -> Optional[bytes]:
    """Download content from a URL and return raw bytes."""
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            return resp.content
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Config file helpers (api_key_config.json in plugin root)
# ---------------------------------------------------------------------------

_PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_API_KEY_CONFIG_FILE = os.path.join(_PLUGIN_DIR, "api_key_config.json")

_GLOBAL_CONFIG: Dict[str, Any] = {
    "base_url": os.environ.get("AGNES_API_BASE", ""),
    "api_key": os.environ.get("AGNES_API_KEY", ""),
    "chat_api_key": "",
    "image_api_key": "",
    "video_api_key": "",
    "chat_model": CHAT_MODEL,
    "image_model": IMAGE_MODEL,
    "video_model": VIDEO_MODEL,
}

# In-memory model list cache (fetched from /v1/models)
_MODELS_CACHE: Dict[str, List[str]] = {}


def _load_config_from_file() -> Dict[str, Any]:
    """Try to load the plugin config from api_key_config.json."""
    try:
        if os.path.exists(_API_KEY_CONFIG_FILE):
            with open(_API_KEY_CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
    except Exception:
        pass
    return {}


def save_config_file(config_data: Dict[str, Any]) -> bool:
    """Persist config data to api_key_config.json. Returns True on success."""
    try:
        os.makedirs(os.path.dirname(_API_KEY_CONFIG_FILE), exist_ok=True)
        with open(_API_KEY_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def _merge_config_into_global() -> None:
    """Merge config-file values into the in-memory global config (env wins)."""
    loaded = _load_config_from_file()
    if not isinstance(loaded, dict):
        return
    # base_url: env > file > default
    if not _GLOBAL_CONFIG.get("base_url"):
        _GLOBAL_CONFIG["base_url"] = loaded.get("base_url", "")
    # api_key: env > file
    if not _GLOBAL_CONFIG.get("api_key"):
        _GLOBAL_CONFIG["api_key"] = loaded.get("api_key", "")
    for purp, cfg_key in PURPOSE_KEYS.items():
        if not _GLOBAL_CONFIG.get(cfg_key):
            _GLOBAL_CONFIG[cfg_key] = loaded.get(cfg_key, "")
    for purp in ("chat", "image", "video"):
        fk = f"{purp}_model"
        if loaded.get(fk):
            _GLOBAL_CONFIG[fk] = loaded.get(fk)


def get_base_url() -> str:
    """Get the API base URL. Priority: env AGNES_API_BASE > config file > default."""
    url = (_GLOBAL_CONFIG.get("base_url") or "").strip()
    if not url:
        loaded = _load_config_from_file()
        url = (loaded.get("base_url") or "").strip()
    if not url:
        url = DEFAULT_BASE_URL
    return url.rstrip("/")


def set_base_url(url: str) -> None:
    _GLOBAL_CONFIG["base_url"] = (url or "").strip()


def get_video_status_url() -> str:
    """Derive the async video status endpoint from base_url (root domain + /agnesapi)."""
    base = get_base_url()
    if base.endswith("/v1"):
        base = base[:-3]
    return base.rstrip("/") + "/agnesapi"


def get_api_key(purpose: Optional[str] = None) -> str:
    """
    Get the API key for a given purpose.
    Priority: purpose-specific config key (chat/image/video) > general api_key > env.

    注意：配置文件是持久真相源，优先于内存缓存 _GLOBAL_CONFIG。
    （_GLOBAL_CONFIG 只在进程启动时合并一次文件，之后文件被外部更新时不会同步，
    若优先读内存会拿到过期旧值导致 401。）env AGNES_API_KEY 仍为最高优先级。
    """
    loaded = _load_config_from_file()
    if purpose in PURPOSE_KEYS:
        cfg_key = PURPOSE_KEYS[purpose]
        # 文件优先，内存缓存兜底
        key = (loaded.get(cfg_key) or "").strip()
        if not key:
            key = (_GLOBAL_CONFIG.get(cfg_key) or "").strip()
        if key:
            return key
    # 通用：文件 > env > 内存。
    # （配置文件是用户在配置节点显式填写的权威值；env 常是装第三方 skill 时遗留的
    #  过时 key，若 env 优先会遮蔽文件有效 key 导致 401。）
    key = (loaded.get("api_key") or "").strip()
    if not key:
        key = (os.environ.get("AGNES_API_KEY") or "").strip()
    if not key:
        key = (_GLOBAL_CONFIG.get("api_key") or "").strip()
    return key or ""


def set_api_key(key: str) -> None:
    _GLOBAL_CONFIG["api_key"] = key


def get_purpose_key(purpose: str) -> str:
    """Alias of get_api_key for a specific purpose."""
    return get_api_key(purpose)


def get_model_default(purpose: str = "chat") -> str:
    fk = f"{purpose}_model"
    val = (_GLOBAL_CONFIG.get(fk) or "").strip()
    if not val:
        val = (DEFAULT_MODELS.get(purpose) or [CHAT_MODEL])[0]
    return val


def set_model_default(purpose: str, model: str) -> None:
    fk = f"{purpose}_model"
    if model:
        _GLOBAL_CONFIG[fk] = model


# ---------------------------------------------------------------------------
# Model list (from GET {base}/models)
# ---------------------------------------------------------------------------

def _model_matches_purpose(model_id: str, purpose: str) -> bool:
    mid = (model_id or "").lower()
    if "image" in mid:
        return purpose == "image"
    if "video" in mid:
        return purpose == "video"
    return purpose == "chat"  # everything else is treated as a text model


def _load_models_from_config(purpose: Optional[str] = None) -> List[str]:
    """Read the cached model list from api_key_config.json (if any).

    purpose 提供时读取 models_{purpose}（如 models_image / models_video），
    兼容旧数据回退到 models 单列表。
    """
    global _MODELS_CACHE
    if purpose:
        if _MODELS_CACHE.get(purpose):
            return _MODELS_CACHE[purpose]
        loaded = _load_config_from_file()
        models = loaded.get(f"models_{purpose}") or loaded.get("models") or []
        result = [m for m in models if isinstance(m, str) and m] if isinstance(models, list) else []
        _MODELS_CACHE[purpose] = result
        return result
    loaded = _load_config_from_file()
    models = loaded.get("models") or []
    return [m for m in models if isinstance(m, str) and m] if isinstance(models, list) else []


# 模块加载时合并一次配置文件（需在 _load_models_from_config 定义之后）
_merge_config_into_global()


def fetch_models_list(key: Optional[str] = None, base_url: Optional[str] = None,
                      force: bool = False, purpose: str = "chat") -> List[str]:
    """
    Fetch the model list from {base}/models and cache it into the config file.

    purpose 决定用哪个 key（chat→chat_api_key、image→image_api_key、video→video_api_key，
    空则回退通用 api_key），结果存到 models_{purpose}，让三类下拉各自读到正确列表。

    Returns the model id list (empty on failure — callers should fall back
    to the built-in defaults).
    """
    global _MODELS_CACHE
    if not force and _MODELS_CACHE.get(purpose):
        return _MODELS_CACHE[purpose]

    # 按用途取 key：image 用 image_api_key、video 用 video_api_key、chat 用 chat_api_key（回退通用）
    key = (key or "").strip() or get_api_key(purpose) or get_api_key()
    base = (base_url or get_base_url()).rstrip("/")
    if not key:
        return []

    url = f"{base}/models"
    try:
        resp = requests.get(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            timeout=5,  # 模型列表拉取应快速失败，不阻塞配置保存
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
    except Exception:
        return []

    models: List[str] = []
    raw = data.get("data", data) if isinstance(data, dict) else data
    if isinstance(raw, list):
        for m in raw:
            mid = m.get("id") if isinstance(m, dict) else m
            if isinstance(mid, str) and mid:
                models.append(mid)

    # Cache into config file so dropdowns can read it offline.
    if models:
        _MODELS_CACHE[purpose] = models
        loaded = _load_config_from_file()
        loaded[f"models_{purpose}"] = models
        loaded["models_fetched_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_config_file(loaded)
    return models


def get_available_models(purpose: str = "chat") -> List[str]:
    """
    Get the dropdown model list for a purpose.

    优先：远程 /v1/models 缓存列表 + 配置已保存的该用途模型值（置顶）。
    兜底：完全没有远程缓存和已保存值时，回退内置默认列表（DEFAULT_MODELS），
    否则 default 值（DEFAULT_MODELS[0]）不在空列表里，会触发 ComfyUI
    "无效输入 / Value not in list" 验证失败（尤其是重装插件后配置文件丢失时）。
    """
    cached = _load_models_from_config(purpose)
    # 当前配置已保存的该用途模型值（始终置顶，避免缓存失效时用户已选模型
    # 不在枚举里触发 ComfyUI 的 "Value not in list" 验证失败）
    saved = (_load_config_from_file().get(f"{purpose}_model") or "").strip()
    merged: List[str] = []
    if saved and saved not in merged:
        merged.append(saved)
    for mid in cached:
        if _model_matches_purpose(mid, purpose) and mid not in merged:
            merged.append(mid)
    if not merged:
        merged = list(DEFAULT_MODELS.get(purpose, [CHAT_MODEL]))
    return merged


# 向后兼容别名：节点模块引用旧的模型列表常量（模块加载时计算一次）
AVAILABLE_CHAT_MODELS = get_available_models("chat")
AVAILABLE_IMAGE_MODELS = get_available_models("image")
AVAILABLE_VIDEO_MODELS = get_available_models("video")


# ---------------------------------------------------------------------------
# API Client
# ---------------------------------------------------------------------------

class AgnesClient:
    """Unified client for all Agnes AI API endpoints."""

    # HTTP statuses that trigger an automatic retry.
    _RETRY_STATUSES = {429, 500, 502, 503, 504, 524}
    _MAX_RETRIES = 3
    _RETRY_BASE_DELAY = 3  # seconds (exponential backoff: 3, 6, 12)

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        self.api_key = api_key
        self.base_url = (base_url or get_base_url()).rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}" if not api_key.startswith("Bearer") else api_key,
            "Content-Type": "application/json",
        })

    # ------------------------------------------------------------------
    # Error helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_error(status_code: int, body_text: str, api_name: str = "API") -> str:
        """Parse an error response and return a clean, human-readable message."""
        text = body_text.strip() if body_text else ""

        # Cloudflare HTML error page
        if text.startswith("<!DOCTYPE") or text.startswith("<html"):
            # Try to extract Cloudflare error info
            title_match = re.search(r"<title>[^<]*?(\d{3}):\s*([^<]*)</title>", text)
            if title_match:
                code = title_match.group(1)
                desc = title_match.group(2)
            else:
                code = str(status_code)
                desc = "server error"

            # Map Cloudflare codes to Chinese messages
            cf_map = {
                "520": "服务器返回未知错误",
                "521": "服务器已宕机",
                "522": "连接超时（服务器未响应）",
                "523": "服务器不可达",
                "524": "服务器处理超时（任务过重）",
                "525": "SSL 握手失败",
                "526": "SSL 证书无效",
                "530": "服务器错误",
            }

            extra = cf_map.get(code, desc)
            return (
                f"[{api_name} 错误] 服务器 {extra} (HTTP {status_code})。\n"
                f"原因：Agnes AI 服务器繁忙或请求处理超时。\n"
                f"建议：稍等 1-2 分钟后重试。"
            )

        # JSON error response
        try:
            if text:
                error_data = json.loads(text)
                error_msg = error_data.get("error", {}).get("message", "")
                if not error_msg and isinstance(error_data.get("error"), str):
                    error_msg = error_data["error"]
                if error_msg:
                    return f"[{api_name} 错误] {error_msg} (HTTP {status_code})"
        except (json.JSONDecodeError, AttributeError):
            pass

        # Fallback: truncate long responses
        if len(text) > 300:
            text = text[:300] + "..."
        return f"[{api_name} 错误] HTTP {status_code}: {text}" if text else f"[{api_name} 错误] HTTP {status_code}"

    def _request_with_retry(self, method: str, url: str, api_name: str,
                            json_payload: dict = None, timeout: int = 300) -> requests.Response:
        """Make an HTTP request with automatic retry on transient server errors."""
        last_error = None
        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                if method == "POST":
                    resp = self.session.post(url, json=json_payload, timeout=timeout)
                else:
                    resp = self.session.get(url, timeout=timeout)

                if resp.status_code == 200:
                    return resp

                if resp.status_code in self._RETRY_STATUSES and attempt < self._MAX_RETRIES:
                    delay = self._RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    last_error = (resp.status_code, resp.text)
                    time.sleep(delay)
                    continue

                # Not retryable or last attempt → raise
                raise RuntimeError(self._clean_error(resp.status_code, resp.text, api_name))

            except requests.exceptions.Timeout:
                if attempt < self._MAX_RETRIES:
                    delay = self._RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"[{api_name} 错误] 请求超时 (>{timeout}秒)。\n"
                    f"建议：Agnes 服务器可能繁忙，请稍后重试。"
                )
            except requests.exceptions.ConnectionError:
                if attempt < self._MAX_RETRIES:
                    delay = self._RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"[{api_name} 错误] 无法连接到 Agnes 服务器。\n"
                    f"建议：请检查网络连接或访问 https://platform.agnes-ai.com/ 确认服务状态。"
                )

        # Should not reach here, but handle gracefully
        if last_error:
            raise RuntimeError(self._clean_error(last_error[0], last_error[1], api_name))
        raise RuntimeError(f"[{api_name} 错误] 请求失败（已重试 {self._MAX_RETRIES} 次）")

    # ------------------------------------------------------------------
    # Chat / LLM
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, Any]],
        model: str = CHAT_MODEL,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stream: bool = False,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Call the chat completions endpoint.

        chat_template_kwargs: 扩展能力，如 {"enable_thinking": True} 开启 Thinking 模式。
        """
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
        resp = self._request_with_retry("POST", url, "Chat", json_payload=payload)

        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError):
            raise RuntimeError(f"[Chat 错误] 意外的响应格式: {data}")

        # agnes-2.5-flash 始终先"思考"：max_tokens 是 推理+正文 的总预算。
        # 预算过小或推理波动时，正文可能为 0。放大预算自动重试一次。
        if not content.strip():
            retry_tokens = max(max_tokens * 4, 4096)
            if max_tokens < retry_tokens:
                payload["max_tokens"] = retry_tokens
                resp = self._request_with_retry("POST", url, "Chat", json_payload=payload)
                data = resp.json()
                try:
                    content = data["choices"][0]["message"]["content"] or ""
                except (KeyError, IndexError):
                    content = ""
                if content.strip():
                    return content
            # 仍为空：给出可操作的提示（附推理摘要便于排查）
            reasoning = data.get("choices", [{}])[0].get("message", {}).get("reasoning_content", "")
            hint = (
                f"[Agnes 提示] 模型把回复预算全部用在了推理上，正文为空。\n"
                f"建议：调大 max_tokens（如 4096），或开启 Thinking 模式获取更完整推理。"
            )
            if reasoning:
                hint += f"\n推理摘要：{str(reasoning)[:120]}"
            return hint
        return content

    # ------------------------------------------------------------------
    # Image Generation
    # ------------------------------------------------------------------

    def generate_image(
        self,
        prompt: str,
        mode: str = "text2img",
        reference_images: Optional[List[Image.Image]] = None,
        size: str = DEFAULT_SIZE,
        n: int = 1,
        model: str = IMAGE_MODEL,
        ratio: Optional[str] = None,
        response_format: str = "url",
    ) -> List[Image.Image]:
        """Generate images via the Agnes image generation API.

        size: 官方推荐档位 "1K"/"2K"/"3K"/"4K"（也兼容 "WxH" 历史精确尺寸）。
        ratio: 与档位式 size 配合的宽高比（如 "16:9"、"2:3"），官方推荐用法。
        response_format: "url"（默认，官方返回 URL）或 "b64_json"（官方直接返回 Base64）。
        """
        url = f"{self.base_url}/images/generations"
        payload = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": n,
        }
        if ratio:
            payload["ratio"] = ratio

        # 官方要求：response_format 必须放 extra_body，不要放顶层
        extra = {"response_format": response_format if response_format in ("url", "b64_json") else "url"}
        if mode == "img2img" and reference_images:
            image_uris = [pil_to_base64_uri(img) for img in reference_images]
            extra["image"] = image_uris
        payload["extra_body"] = extra

        resp = self._request_with_retry("POST", url, "Image", json_payload=payload)

        data = resp.json()
        images = []
        for item in data.get("data", []):
            image_url = item.get("url")
            if image_url:
                pil_img = download_url_to_pil(image_url)
                if pil_img:
                    images.append(pil_img)
            else:
                # b64_json 兜底（部分网关默认返回 Base64）
                b64 = item.get("b64_json")
                if b64:
                    try:
                        img_data = base64.b64decode(b64)
                        pil_img = Image.open(BytesIO(img_data)).convert("RGB")
                        images.append(pil_img)
                    except Exception:
                        pass

        if not images:
            raise RuntimeError("[Image 错误] 服务器未返回任何图片，请尝试修改提示词或重试。")

        return images

    # ------------------------------------------------------------------
    # Video Generation (async with polling)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_v25_style(model: str) -> bool:
        """2.5-style video API uses seconds / size="720P" / aspect_ratio params."""
        return bool(model) and model.startswith("agnes-video-2.5")

    @staticmethod
    def _fix_v25_aspect(aspect_ratio: str) -> str:
        """Map unsupported aspect ratios to the nearest supported one."""
        ar = (aspect_ratio or "16:9").strip()
        return V25_ASPECT_FIX.get(ar, ar)

    def generate_video(
        self,
        prompt: str,
        mode: str = "text2video",
        reference_images: Optional[List[Image.Image]] = None,
        model: str = VIDEO_MODEL,
        negative_prompt: Optional[str] = None,
        extra_body_mode: Optional[str] = None,
        num_frames: int = DEFAULT_VIDEO_FRAMES,
        frame_rate: int = DEFAULT_VIDEO_FPS,
        num_inference_steps: Optional[int] = None,
        seed: Optional[int] = None,
        size: Optional[str] = None,
        quality: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        max_wait: int = 600,
        output_dir: Optional[str] = None,
        audios: Optional[List[str]] = None,
    ) -> Optional[str]:
        """
        Generate a video via the Agnes video generation API.

        Endpoint: POST /v1/videos  →  GET {root}/agnesapi?video_id=... (async polling)

        Two API generations are handled automatically based on the model:
        - agnes-video-2.5* (2.5 style): seconds / size="720P" / aspect_ratio / mode text|keyframe|reference
        - others (v2.0 style): num_frames (8n+1) / frame_rate / width / height / extra_body.mode

        Args:
            prompt: Video description.
            mode: "text2video" or "img2video".
            reference_images: List of PIL Images for img2video.
            model: Model identifier.
            negative_prompt: Optional negative prompt (v2.0 style only).
            extra_body_mode: Optional keyframes flag (e.g. "keyframes").
            num_frames: Frame count (must be 8n+1, max 441) — v2.0 style.
            frame_rate: Frame rate (fps).
            num_inference_steps: Optional inference steps (v2.0 style).
            seed: Optional random seed (v2.0 style).
            size: Output resolution "WxH" (v2.0 style).
            quality: "1K"/"2K"/"4K" (2.5 style → "720P"/"960P"/"2K").
            aspect_ratio: "W:H" (2.5 style).
            max_wait: Maximum seconds to wait for completion.
            output_dir: Directory to save the video.
        """
        if self._is_v25_style(model):
            return self._generate_video_v25(
                prompt=prompt,
                mode=mode,
                reference_images=reference_images,
                model=model,
                num_frames=num_frames,
                frame_rate=frame_rate,
                quality=quality,
                aspect_ratio=aspect_ratio,
                max_wait=max_wait,
                output_dir=output_dir,
                extra_body_mode=extra_body_mode,
                seed=seed,
                audios=audios,
            )
        return self._generate_video_v20(
            prompt=prompt,
            mode=mode,
            reference_images=reference_images,
            model=model,
            negative_prompt=negative_prompt,
            extra_body_mode=extra_body_mode,
            num_frames=num_frames,
            frame_rate=frame_rate,
            num_inference_steps=num_inference_steps,
            seed=seed,
            size=size,
            max_wait=max_wait,
            output_dir=output_dir,
        )

    # ---- v2.0 style (legacy) ----

    def _generate_video_v20(
        self,
        prompt: str,
        mode: str,
        reference_images: Optional[List[Image.Image]],
        model: str,
        negative_prompt: Optional[str],
        extra_body_mode: Optional[str],
        num_frames: int,
        frame_rate: int,
        num_inference_steps: Optional[int],
        seed: Optional[int],
        size: Optional[str],
        max_wait: int,
        output_dir: Optional[str],
    ) -> Optional[str]:
        # Validate num_frames
        if (num_frames - 1) % 8 != 0:
            raise ValueError("num_frames must satisfy (num_frames - 1) % 8 == 0")
        if num_frames > 441:
            raise ValueError("num_frames must be <= 441")

        # --- Parse size into width/height ---
        width = None
        height = None
        if size:
            try:
                parts = size.split("x")
                width = int(parts[0])
                height = int(parts[1])
            except (ValueError, IndexError):
                pass  # fall through, API will use defaults

        # --- Build submission payload ---
        url = f"{self.base_url}/videos"
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "num_frames": num_frames,
            "frame_rate": frame_rate,
        }
        if negative_prompt and negative_prompt.strip():
            payload["negative_prompt"] = negative_prompt.strip()
        if width is not None:
            payload["width"] = width
        if height is not None:
            payload["height"] = height
        if seed is not None:
            payload["seed"] = seed
        if num_inference_steps is not None:
            payload["num_inference_steps"] = num_inference_steps

        # Image-to-video: single image or multi-image via extra_body
        if mode == "img2video" and reference_images:
            payload["mode"] = "ti2vid"
            image_uris = [pil_to_base64_raw(img) for img in reference_images]
            if len(image_uris) == 1:
                payload["image"] = image_uris[0]
            else:
                payload["extra_body"] = {"image": image_uris}
            if extra_body_mode:
                payload["mode"] = extra_body_mode
                payload.setdefault("extra_body", {})
                payload["extra_body"]["mode"] = extra_body_mode

        return self._submit_and_poll(payload, model, max_wait, output_dir, mode)

    # ---- 2.5 style (seconds / 720P / aspect_ratio) ----

    def _generate_video_v25(
        self,
        prompt: str,
        mode: str,
        reference_images: Optional[List[Image.Image]],
        model: str,
        num_frames: int,
        frame_rate: int,
        quality: Optional[str],
        aspect_ratio: Optional[str],
        max_wait: int,
        output_dir: Optional[str],
        extra_body_mode: Optional[str] = None,
        seed: Optional[int] = None,
        audios: Optional[List[str]] = None,
    ) -> Optional[str]:
        # --- Build submission payload ---
        url = f"{self.base_url}/videos"
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": 1,
        }
        # size: flash is fixed "720P"; others support 720P/960P/2K
        if model == "agnes-video-2.5-flash":
            payload["size"] = "720P"
        else:
            payload["size"] = V25_SIZE_MAP.get(quality or "1K", "720P")
        payload["aspect_ratio"] = self._fix_v25_aspect(aspect_ratio or "16:9")

        # seconds: derived from frames/fps, clamped to "4"-"12"
        seconds = int(round(num_frames / frame_rate)) if frame_rate else 5
        seconds = max(4, min(12, seconds))
        payload["seconds"] = str(seconds)
        if seed is not None:
            payload["seed"] = seed

        # mode: text / keyframe / reference
        # 官方规则：keyframe 用 first_frame/last_frame（首尾帧控制，不允许 images/audios）；
        #          reference 用 images（≤5）+ audios；text 不允许任何媒体字段
        if not reference_images and not audios:
            payload["mode"] = "text"
        elif mode == "img2video" and extra_body_mode == "keyframes" and not audios:
            # 首尾帧控制（有音频时不能 keyframe，降级为 reference）
            image_uris = [pil_to_base64_uri(img) for img in reference_images[:5]]
            payload["mode"] = "keyframe"
            payload["first_frame"] = image_uris[0]
            if len(image_uris) >= 2:
                payload["last_frame"] = image_uris[1]
        else:
            payload["mode"] = "reference"
            if reference_images:
                payload["images"] = [pil_to_base64_uri(img) for img in reference_images[:5]]
            if audios:
                payload["audios"] = audios

        return self._submit_and_poll(payload, model, max_wait, output_dir, mode)

    # ---- Shared submit + poll ----

    def _submit_and_poll(self, payload: Dict[str, Any], model: str,
                         max_wait: int, output_dir: Optional[str], mode: str) -> Optional[str]:
        """Submit a video task and poll until completion (or timeout).

        自适应两种网关协议：
        - official（apihub.agnes-ai.com / .cn）: video_id + GET /agnesapi 轮询 + 响应内 URL 下载
        - NewAPI 反代: 无 video_id，用 id；轮询 GET /v1/videos/{id}，完成后 GET /v1/videos/{id}/content
        """
        url = f"{self.base_url}/videos"
        gateway = _GATEWAY_CACHE.get(self.base_url)

        submit_payload = _newapi_slim_payload(payload) if gateway == "newapi" else payload
        try:
            resp = self._request_with_retry("POST", url, "Video", json_payload=submit_payload, timeout=60)
            data = resp.json()
        except RuntimeError as e:
            msg = str(e)
            # 400 且命中 NewAPI 特征错误 → 判定 NewAPI，精简 payload 重发一次
            if any(k in msg for k in ("fail_to_fetch_task", "Invalid URL", "invalid_request")):
                _GATEWAY_CACHE[self.base_url] = "newapi"
                print("[Agnes Video] 检测到 NewAPI 网关特征，降级精简 payload 重试")
                resp = self._request_with_retry("POST", url, "Video",
                                                json_payload=_newapi_slim_payload(payload), timeout=60)
                data = resp.json()
            else:
                raise
        print(f"[Agnes Video] submit response = {data}")

        # 网关探测：官方必须带 video_id；NewAPI 用 id/task_id
        if gateway is None:
            if "video_id" in data:
                gateway = "official"
            elif data.get("id") or data.get("task_id"):
                gateway = "newapi"
            if gateway:
                _GATEWAY_CACHE[self.base_url] = gateway
                print(f"[Agnes Video] 网关类型 = {gateway}")

        video_id = data.get("video_id") or data.get("id") or data.get("task_id")
        if not video_id:
            raise RuntimeError(
                f"[Video 错误] 服务器未返回任务 ID（video_id/id/task_id 均缺失）。\n"
                f"目标网关可能不是官方 Agnes 端点（如 NewAPI 反代响应不含 video_id）。\n"
                f"原始响应: {data}"
            )
        print(f"[Agnes Video] task id = {video_id}（网关 {gateway}）")

        # --- Poll for result ---
        status_url = self._video_status_url()
        poll_interval = 2  # 官方建议 1-2 秒；遇 429 自动退避翻倍
        elapsed = 0
        attempt = 0

        while elapsed < max_wait:
            attempt += 1
            print(f"[Agnes Video] poll attempt {attempt}, waiting {poll_interval}s...")
            time.sleep(poll_interval)
            elapsed += poll_interval

            try:
                if gateway == "newapi":
                    status_resp = self.session.get(
                        f"{self.base_url}/videos/{video_id}",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        timeout=30,
                    )
                else:
                    params = {"video_id": video_id}
                    if self._is_v25_style(model):
                        params["model_name"] = model
                    status_resp = self.session.get(
                        status_url,
                        params=params,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        timeout=30,
                    )
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                continue

            if status_resp.status_code == 429:
                # 查询限流：轮询间隔退避（官方直连实测也会撞 429）
                poll_interval = min(poll_interval * 2, 30)
                print(f"[Agnes Video] poll attempt {attempt} HTTP 429 → 间隔退避至 {poll_interval}s")
                continue
            if status_resp.status_code != 200:
                print(f"[Agnes Video] poll attempt {attempt} returned HTTP {status_resp.status_code}")
                continue

            status_data = status_resp.json()
            state = status_data.get("status")
            print(f"[Agnes Video] poll attempt {attempt} status = {state}")

            if state == "completed":
                if gateway == "newapi":
                    # NewAPI：查询响应不带 url，直接 GET /videos/{id}/content 取 MP4
                    video_bytes = self._newapi_download(video_id)
                    if not video_bytes:
                        raise RuntimeError("[Video 错误] NewAPI 视频文件下载失败（/content 无有效数据）。")
                else:
                    video_url = _extract_video_url(status_data)
                    if not video_url:
                        resp_dump = str(status_data)
                        if len(resp_dump) > 600:
                            resp_dump = resp_dump[:600] + "..."
                        raise RuntimeError(
                            f"[Video 错误] 任务状态为 completed，但未找到 video_url。\n"
                            f"API 原始响应: {resp_dump}"
                        )
                    print(f"[Agnes Video] video_url = {video_url}")
                    video_bytes = download_url_to_bytes(video_url, timeout=120)
                    if not video_bytes:
                        raise RuntimeError("[Video 错误] 视频文件下载失败。")

                # Save
                save_dir = output_dir if output_dir else tempfile.gettempdir()
                os.makedirs(save_dir, exist_ok=True)
                timestamp = int(time.time())
                filename = f"agnes_video_{mode}_{timestamp}_{video_id[-8:]}.mp4"
                save_path = os.path.join(save_dir, filename)
                with open(save_path, "wb") as f:
                    f.write(video_bytes)
                return save_path

            elif state in ("failed", "error"):
                error_msg = status_data.get("error", "Unknown error")
                if isinstance(error_msg, dict):
                    error_msg = error_msg.get("message", str(error_msg))
                hint = ""
                error_lower = str(error_msg).lower()
                if "cuda out of memory" in error_lower or "oom" in error_lower:
                    hint = "\n原因：Agnes 服务器 GPU 显存不足。\n建议：降低画质（1K）或减少帧数后重试。"
                elif "no available channel" in error_lower or "503" in error_lower:
                    hint = "\n原因：Agnes 视频模型无可用计算节点。\n建议：稍等 2-5 分钟后重试。"
                elif "负载饱和" in error_lower or "429" in error_lower:
                    hint = "\n原因：NewAPI 分组上游负载饱和。\n建议：稍等 20-60 秒后重试（插件会自动退避）。"
                raise RuntimeError(f"[Video 错误] 视频生成失败: {error_msg}{hint}")

        gw_hint = ""
        if gateway == "newapi":
            gw_hint = (
                "\n（NewAPI 网关排队较长：实测单条约 10+ 分钟，排队为主；"
                "建议把视频节点的 max_wait_seconds 调大到 1500-1800）"
            )
        raise TimeoutError(
            f"[Video 错误] 视频生成超时（已等待 {max_wait} 秒，task id: {video_id}）。\n"
            f"建议：减少帧数或稍后重试。{gw_hint}"
        )

    def _newapi_download(self, video_id: str) -> Optional[bytes]:
        """NewAPI：GET /v1/videos/{id}/content 取视频二进制。"""
        try:
            r = self.session.get(
                f"{self.base_url}/videos/{video_id}/content",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=120,
            )
            if r.status_code == 200 and r.content:
                return r.content
            print(f"[Agnes Video] /content 下载 HTTP {r.status_code}")
        except Exception as e:
            print(f"[Agnes Video] /content 下载异常: {str(e)[:120]}")
        return None

    def _video_status_url(self) -> str:
        """Root-domain agnesapi endpoint derived from base_url."""
        base = self.base_url
        if base.endswith("/v1"):
            base = base[:-3]
        return base.rstrip("/") + "/agnesapi"

    # ------------------------------------------------------------------
    # Image Understanding / Reverse Prompt (via vision chat)
    # ------------------------------------------------------------------

    def reverse_prompt(
        self,
        image: Image.Image,
        model: str = CHAT_MODEL,
        detail: str = "detailed",
    ) -> str:
        """
        Analyze an image and generate a prompt that could reproduce it.

        Args:
            image: Input PIL Image.
            model: Vision-capable model identifier.
            detail: "brief" or "detailed" analysis level.

        Returns:
            Generated prompt / description.
        """
        image_uri = pil_to_base64_uri(image)

        if detail == "detailed":
            system_prompt = (
                "You are an expert at analyzing images and writing prompts for "
                "AI image generation models. Describe the image in extreme detail: "
                "subject, composition, lighting, color palette, style, mood, camera angle, "
                "depth of field, textures, and any distinctive elements. "
                "Output ONLY the prompt, no additional commentary."
            )
        else:
            system_prompt = (
                "You are an expert at analyzing images and writing prompts for "
                "AI image generation models. Write a concise prompt describing the key "
                "elements of this image. Output ONLY the prompt, no additional commentary."
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_uri}},
                    {
                        "type": "text",
                        "text": "Please describe this image as an AI image generation prompt.",
                    },
                ],
            },
        ]

        return self.chat(messages, model=model, temperature=0.3, max_tokens=2048)


# ---------------------------------------------------------------------------
# Global state helpers (shared across nodes)
# ---------------------------------------------------------------------------

def get_client(purpose: str = "chat", api_key: Optional[str] = None) -> AgnesClient:
    """
    Build an AgnesClient using the purpose-specific key (or an explicit override).
    """
    key = (api_key or "").strip() or get_api_key(purpose)
    if not key:
        raise ValueError(
            "未配置 Agnes API Key。请在「Agnes API Key Config」节点中填写对应用途的 API Key，"
            "或在节点输入框直接填写（可留空自动使用配置）。"
        )
    return AgnesClient(key, base_url=get_base_url())


def get_global_config() -> Dict[str, Any]:
    return dict(_GLOBAL_CONFIG)


def set_global_model(model_type: str, model_name: str) -> None:
    _GLOBAL_CONFIG[model_type] = model_name


# Local reference for the module docstring URL (kept simple)
BASE_URL = DEFAULT_BASE_URL  # backward-compatible alias
VIDEO_STATUS_URL = ""  # computed at runtime via client._video_status_url()
