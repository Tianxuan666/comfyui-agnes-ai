"""
Agnes API Key Config 节点（中文版）
==================================
集中配置插件参数，保存到 api_key_config.json，所有 Agnes 节点自动读取：

- base_url       ：自定义 API 接口地址（默认 https://apihub.agnes-ai.com/v1）
- api_key        ：通用 / 聊天用 API Key（也可用环境变量 AGNES_API_KEY）
- image_api_key  ：图片生成专用 API Key（留空则回退到通用 Key）
- video_api_key  ：视频生成专用 API Key（留空则回退到通用 Key）
- 模型下拉列表    ：选项来自 /v1/models 缓存列表 + 内置默认模型

运行一次该节点即保存。保存后：
1) 运行时各节点会立即读取最新配置（无需重启 ComfyUI）
2) 下拉列表出现的新模型，需要刷新浏览器 / 重新添加节点后才可见
"""

import json
import os
from typing import Tuple

from ..api import (
    get_base_url,
    get_api_key,
    get_available_models,
    get_model_default,
    fetch_models_list,
    save_config_file,
    _load_config_from_file,
    _GLOBAL_CONFIG,
    CHAT_MODEL,
    IMAGE_MODEL,
    VIDEO_MODEL,
)

PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(PLUGIN_DIR, "api_key_config.json")


def _mask(key: str) -> str:
    """脱敏显示 Key：保留前 6 后 4。"""
    key = (key or "").strip()
    if not key:
        return "(未设置)"
    if len(key) <= 10:
        return key[:3] + "****"
    return key[:6] + "****" + key[-4:]


class AgnesAPIKeyConfig:
    """集中保存 Agnes 配置：Base URL、三类 API Key、三个模型。"""

    CATEGORY = "Agnes AI"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("status", "summary", "model_list")
    FUNCTION = "save_key"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        cfg = _load_config_from_file()
        if not isinstance(cfg, dict):
            cfg = {}

        base_url = (cfg.get("base_url") or get_base_url() or "https://apihub.agnes-ai.com/v1")
        api_key = cfg.get("api_key", "")
        image_key = cfg.get("image_api_key", "")
        video_key = cfg.get("video_api_key", "")
        chat_key = cfg.get("chat_api_key", "")

        chat_model = cfg.get("chat_model") or get_model_default("chat") or CHAT_MODEL
        image_model = cfg.get("image_model") or get_model_default("image") or IMAGE_MODEL
        video_model = cfg.get("video_model") or get_model_default("video") or VIDEO_MODEL

        return {
            "required": {
                "base_url": ("STRING", {
                    "multiline": False,
                    "default": base_url,
                    "placeholder": "https://apihub.agnes-ai.com/v1",
                    "tooltip": "Agnes API 接口地址（Base URL）。\n国际：https://apihub.agnes-ai.com/v1\n国内：https://apihub.agnes-ai.cn/v1\n可填写自建代理 / 中转地址",
                }),
                "api_key": ("STRING", {
                    "multiline": False,
                    "default": api_key,
                    "placeholder": "sk-xxxxxxxx...（通用 / 聊天用）",
                    "tooltip": "通用 API Key（聊天、反推提示词等文本任务用）。\n留空则使用环境变量 AGNES_API_KEY。\n图片 / 视频有独立 Key 时，各自优先使用独立 Key。",
                }),
                "image_api_key": ("STRING", {
                    "multiline": False,
                    "default": image_key,
                    "placeholder": "sk-xxxxxxxx...（图片生成专用，可留空）",
                    "tooltip": "图片生成专用 API Key（文生图 / 图生图节点使用）。\n留空则自动回退到上面的通用 api_key。",
                }),
                "video_api_key": ("STRING", {
                    "multiline": False,
                    "default": video_key,
                    "placeholder": "sk-xxxxxxxx...（视频生成专用，可留空）",
                    "tooltip": "视频生成专用 API Key（文生视频 / 图生视频节点使用）。\n留空则自动回退到上面的通用 api_key。\n提示：免费视频模型每分钟限 1 个任务，请排队。",
                }),
                "chat_model": (get_available_models("chat"), {
                    "default": chat_model,
                    "tooltip": "对话 / 反推提示词使用的模型（默认 agnes-2.5-flash）。\n列表来自 /v1/models，可直接输入自定义模型名。",
                }),
                "image_model": (get_available_models("image"), {
                    "default": image_model,
                    "tooltip": "图片生成模型（默认 agnes-image-2.5-flash）。\n列表来自 /v1/models，可直接输入自定义模型名。",
                }),
                "video_model": (get_available_models("video"), {
                    "default": video_model,
                    "tooltip": "视频生成模型（默认 agnes-video-2.5-flash）。\n列表来自 /v1/models，可直接输入自定义模型名。\nagnes-video-2.5* 系列自动使用 seconds / 720P 参数格式。",
                }),
                "refresh_models": ("BOOLEAN", {
                    "default": False,
                    "label_on": "是 - 从 /v1/models 拉取模型列表",
                    "label_off": "否 - 只保存配置",
                    "tooltip": "保存时调用 GET {接口地址}/models 拉取最新模型列表并缓存到配置。\n刷新后需刷新浏览器页面，模型下拉列表才会出现新选项。",
                }),
                "clear_key": ("BOOLEAN", {
                    "default": False,
                    "label_on": "是 - 清除已保存配置",
                    "label_off": "否 - 保存 / 更新配置",
                    "tooltip": "设为 YES 运行时：删除 api_key_config.json 中的 Key 与模型配置（不删除模型缓存）。",
                }),
            },
            "hidden": {},
        }

    def save_key(
        self,
        base_url: str,
        api_key: str,
        image_api_key: str,
        video_api_key: str,
        chat_model: str,
        image_model: str,
        video_model: str,
        refresh_models: bool = False,
        clear_key: bool = False,
    ) -> Tuple[str, str, str]:
        """保存配置到 api_key_config.json；可选择拉取 /v1/models 模型列表。"""
        cfg = _load_config_from_file()
        if not isinstance(cfg, dict):
            cfg = {}

        # ---- 清除模式 ----
        if clear_key:
            for k in ("api_key", "chat_api_key", "image_api_key", "video_api_key"):
                cfg.pop(k, None)
            for k in ("chat_model", "image_model", "video_model", "base_url"):
                cfg.pop(k, None)
            # 同步清理内存配置，避免运行时仍读到旧值
            for k in ("api_key", "base_url", "chat_api_key", "image_api_key", "video_api_key",
                      "chat_model", "image_model", "video_model"):
                _GLOBAL_CONFIG.pop(k, None)
            # 保留 models 缓存，方便下拉列表继续使用
            ok = save_config_file(cfg)
            status = ("[OK] 已清除保存的 Key 与配置（模型列表缓存保留）。" if ok
                      else "[Error] 清除配置失败。")
            return (status, "", "")

        # ---- 保存模式 ----
        base_url = (base_url or "https://apihub.agnes-ai.com/v1").strip()
        api_key = (api_key or "").strip()
        image_api_key = (image_api_key or "").strip()
        video_api_key = (video_api_key or "").strip()

        if not base_url.startswith(("http://", "https://")):
            return ("[Error] Base URL 必须以 http:// 或 https:// 开头。", "", "")

        cfg["base_url"] = base_url
        # 空输入保留原值，避免 UI 留空误清空已保存的 Key（真正清空请用 clear_key 模式）
        cfg["api_key"] = api_key or cfg.get("api_key", "")
        cfg["chat_api_key"] = (cfg.get("chat_api_key") or "").strip()  # 保留原值
        cfg["image_api_key"] = image_api_key or cfg.get("image_api_key", "")
        cfg["video_api_key"] = video_api_key or cfg.get("video_api_key", "")
        if chat_model:
            cfg["chat_model"] = chat_model
        if image_model:
            cfg["image_model"] = image_model
        if video_model:
            cfg["video_model"] = video_model

        # 拉取模型列表（可选）：按用途分别用对应 key 拉取，三类下拉各自读到正确列表
        fetched_info = ""
        if refresh_models:
            try:
                counts = []
                # 关键：用「用户刚填的 key」拉取。此时新 key 尚未写盘，
                # 若靠 fetch 内部 get_api_key 读磁盘会拿到旧值/空值导致拉取失败。
                _chat_key = (api_key or cfg.get("api_key", "")).strip()
                _image_key = (image_api_key or cfg.get("image_api_key", "") or _chat_key).strip()
                _video_key = (video_api_key or cfg.get("video_api_key", "") or _chat_key).strip()
                for purp, label, k in (("chat", "对话", _chat_key),
                                       ("image", "图片", _image_key),
                                       ("video", "视频", _video_key)):
                    ms = fetch_models_list(key=k, base_url=base_url, force=True, purpose=purp)
                    counts.append(f"{label} {len(ms)}")
                # fetch 内部已把 models_{purpose} 写盘，这里合并回 cfg，避免随后 save_config_file(cfg) 覆盖
                _latest = _load_config_from_file()
                for _p in ("chat", "image", "video"):
                    _k = f"models_{_p}"
                    if _k in _latest:
                        cfg[_k] = _latest[_k]
                if "models_fetched_at" in _latest:
                    cfg["models_fetched_at"] = _latest["models_fetched_at"]
                fetched_info = ("\n[模型列表] 已按用途从 /v1/models 分别拉取并缓存："
                                + "、".join(counts)
                                + "（请刷新浏览器查看下拉新选项）。")
            except Exception as e:
                fetched_info = "\n[模型列表] 拉取异常：" + str(e)[:200]

        ok = save_config_file(cfg)
        if not ok:
            return ("[Error] 保存配置文件失败，请检查目录写权限。", "", "")

        # 热更新内存配置，运行时节点立即生效
        _GLOBAL_CONFIG["base_url"] = base_url
        _GLOBAL_CONFIG["api_key"] = api_key or cfg.get("api_key", "")
        _GLOBAL_CONFIG["image_api_key"] = image_api_key or cfg.get("image_api_key", "")
        _GLOBAL_CONFIG["video_api_key"] = video_api_key or cfg.get("video_api_key", "")
        _GLOBAL_CONFIG["chat_api_key"] = cfg.get("chat_api_key", "")
        _GLOBAL_CONFIG["chat_model"] = chat_model or CHAT_MODEL
        _GLOBAL_CONFIG["image_model"] = image_model or IMAGE_MODEL
        _GLOBAL_CONFIG["video_model"] = video_model or VIDEO_MODEL

        summary = (
            "Base URL：" + base_url + "\n"
            "通用/聊天 Key：" + (_mask(cfg.get("api_key", "")) or _mask(cfg.get("chat_api_key", ""))) + "\n"
            "图片 Key：" + (_mask(cfg.get("image_api_key", "")) or _mask(cfg.get("api_key", ""))) + "\n"
            "视频 Key：" + (_mask(cfg.get("video_api_key", "")) or _mask(cfg.get("api_key", ""))) + "\n"
            "模型：" + (chat_model or cfg.get("chat_model", "")) + " / "
            + (image_model or cfg.get("image_model", "")) + " / "
            + (video_model or cfg.get("video_model", ""))
        )
        status = (
            "[OK] 配置已保存到 " + os.path.basename(CONFIG_FILE) + "。"
            "各节点运行时会自动读取，无需重启。" + fetched_info
        )
        model_list = "、".join(get_available_models("chat") + get_available_models("image") + get_available_models("video"))
        return (status, summary, model_list)


__all__ = ["AgnesAPIKeyConfig"]
