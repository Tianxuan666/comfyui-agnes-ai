# ComfyUI Agnes AI Extension

ComfyUI 自定义节点插件，让你在 ComfyUI 中直接调用 Agnes AI 的全模态模型。

## 功能节点

| 节点名称 | 功能 | 模型 |
|---------|------|------|
| **Agnes API Key Config** | 🔑 持久化保存 API Key（推荐首次运行） | — |
| **Agnes LLM Chat** | LLM 文本对话 | agnes-2.5-flash |
| **Agnes Image Reverse Prompt** | 图像反推提示词 | agnes-2.5-flash (vision) |
| **Agnes Image-to-Image** | 图生图 / 图片编辑（支持多图输入） | agnes-image-2.1-flash |
| **Agnes Text-to-Image** | 文生图 | agnes-image-2.1-flash |
| **Agnes Image-to-Video** | 图生视频（支持多图/关键帧） | agnes-video-v2.0 |
| **Agnes Text-to-Video** | 文生视频 | agnes-video-v2.0 |

## 安装方法

### 方法一：ComfyUI-Manager 安装（推荐）

1. 打开 ComfyUI → 右上角 **Manager** 按钮
2. 选择 **「Install via Git URL」**
3. 粘贴仓库地址：
   ```
   https://github.com/Tianxuan666/comfyui-agnes-ai
   ```
4. 点击安装，完成后重启 ComfyUI 即可

### 方法二：Git 克隆

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Tianxuan666/comfyui-agnes-ai.git
cd comfyui-agnes-ai
pip install -r requirements.txt
```

### 方法三：手动安装

1. 下载本仓库 ZIP 并解压到 `ComfyUI/custom_nodes/` 目录（文件夹名保持 `comfyui-agnes-ai`）
2. 安装依赖：`pip install -r requirements.txt`
3. 重启 ComfyUI

## 获取 API Key

1. 访问 [https://platform.agnes-ai.com/](https://platform.agnes-ai.com/)
2. 注册/登录账号
3. 创建 API Key（目前免费）

## 快速开始：配置 API Key

**推荐方式** — 使用 `Agnes API Key Config` 节点：

1. 在节点菜单 → **Agnes AI** → 添加 **Agnes API Key Config**
2. 在 `api_key` 输入框填入你的 API Key（例如 `sk-xxx...`）
3. 运行一次（Ctrl+Enter / Queue Prompt）
4. Key 会自动保存到插件目录的 `api_key_config.json` 文件中
5. 之后所有其他 Agnes 节点的 `api_key` 字段留空即可自动加载

**备用方式** — 环境变量或直接输入：
- 环境变量：设置 `AGNES_API_KEY`（优先级最高）
- 直接输入：在每个节点的 `api_key` 字段手动填写

### API Key 加载优先级

```
环境变量 AGNES_API_KEY  >  api_key_config.json  >  运行时回退加载  >  节点输入框手动填写
```

> 注意：`api_key` widget 始终显示灰色 placeholder `sk-...`，不会明文显示真实 Key。

## 节点使用说明

### 🔑 Agnes API Key Config
- **首次运行即可**，将 API Key 持久化保存
- Key 以明文存储在 `api_key_config.json`（仅本机可访问）
- 设置 `clear_key = YES` 可清除已保存的 Key
- 输出 `status` 和 `masked_key` 供确认

### Agnes LLM Chat
- 输入文本消息，获取 LLM 回复
- 可选设置 System Prompt 控制 AI 行为
- 可调节 temperature（0.0-2.0）和 max_tokens

### Agnes Image Reverse Prompt
- 输入图片，自动分析并生成可复现该图片的提示词
- 同时输出详细版和简洁版提示词

### Agnes Image-to-Image（支持多图输入）
- 输入参考图 + 文本描述，生成编辑后的图片
- **支持最多 4 张参考图同时输入**
- **画质选择**：1K / 2K / 4K
- **宽高比**：1:1, 2:3, 3:4, 4:5, 9:16, 9:21, 3:2, 4:3, 5:4, 16:9, 21:9
- Strength 控制修改程度（0=尽量保持原图，1=自由发挥）
- 输出：`images` (IMAGE) + `resolution` (STRING)

### Agnes Text-to-Image
- 纯文本描述生成图片
- **画质选择**：1K / 2K / 4K
- **宽高比**：1:1, 2:3, 3:4, 4:5, 9:16, 9:21, 3:2, 4:3, 5:4, 16:9, 21:9
- 可一次生成最多 4 张
- 输出：`images` (IMAGE) + `resolution` (STRING)

### Agnes Image-to-Video（支持多图/关键帧）
- 一张图或多张图生成视频动画
- 支持设置关键帧（start -> end）
- 支持最多 4 张参考图输入
- **画质选择**：1K / 2K
- **宽高比**：1:1, 2:3, 3:4, 4:5, 9:16, 9:21, 3:2, 4:3, 5:4, 16:9, 21:9
- **关键帧模式**：normal / keyframes
- **negative_prompt**：可选，过滤不想要的内容
- **目标时长**：约 3 秒 / 5 秒 / 10 秒 / 18 秒 / 自定义
- 可调节帧数（9-441，8n+1 格式）、帧率（1-60fps）、推理步数
- 提交后按 `video_id` 查询生成结果
- 输出：`video` (VIDEO) + `resolution` (STRING)
- 视频保存到 `ComfyUI/output/agnes_videos/` 目录

### 图生视频输入说明

- 单图模式：只填写 `image`
- 双图过渡：填写 `image` + `end_frame_image`
- 多图指导：继续填写 `reference_image_3` / `reference_image_4`
- 关键帧动画：把 `keyframes_mode` 设为 `keyframes`

对应官方接口会发送：

- 单图：`image`
- 多图：`extra_body.image`
- 关键帧：`extra_body.mode = "keyframes"`

### Agnes Text-to-Video
- 纯文本描述生成视频
- **画质选择**：1K / 2K
- **宽高比**：1:1, 2:3, 3:4, 4:5, 9:16, 9:21, 3:2, 4:3, 5:4, 16:9, 21:9
- **negative_prompt**：可选，过滤不想要的内容
- **目标时长**：约 3 秒 / 5 秒 / 10 秒 / 18 秒 / 自定义
- 可调节帧数（9-441，8n+1）、帧率（1-60fps）、推理步数、seed
- 提交后按 `video_id` 查询生成结果
- 输出：`video` (VIDEO) + `resolution` (STRING)
- 视频保存到 `ComfyUI/output/agnes_videos/` 目录

### 视频时长预设

`seconds = num_frames / frame_rate`

| 目标时长 | 推荐参数 |
|------|------|
| 约 3 秒 | `num_frames=81`, `frame_rate=24` |
| 约 5 秒 | `num_frames=121`, `frame_rate=24` |
| 约 10 秒 | `num_frames=241`, `frame_rate=24` |
| 约 18 秒 | `num_frames=441`, `frame_rate=24` |

如果选择 `自定义`，则继续使用节点里手动填写的 `num_frames` 和 `frame_rate`。

### 视频结果查询
- 推荐使用 `video_id` 查询最终结果
- 建议轮询间隔：5 秒

```bash
curl --location --request GET 'https://apihub.agnes-ai.com/agnesapi?video_id=<VIDEO_ID>' \
  --header 'Authorization: Bearer <API_KEY>'
```

返回结果中，`status=completed` 时会包含最终的 `video_url`。

## 视频输出类型

视频节点输出类型按优先级自动选择：

| 环境 | 输出类型 | 说明 |
|------|---------|------|
| ComfyUI v1.7+ 自带 | `VIDEO` | 原生 VideoFromFile，可直连 `SaveVideo` |
| 安装了 VHS | `VHS_VIDEOINFO` | dict 格式，兼容视频工作流 |
| 都没有 | `STRING` | 文件路径字符串 |

## 画质 × 宽高比对照表

### 图片生成（1K / 2K / 4K）

| 比例 | 1K | 2K | 4K |
|------|------|------|------|
| 1:1 | 1024×1024 | 2048×2048 | 4096×4096 |
| 16:9 | 1816×1024 | 3640×2048 | 7280×4096 |
| 9:16 | 1024×1816 | 2048×3640 | 4096×7280 |
| 21:9 | 2384×1024 | 4776×2048 | 9552×4096 |
| 9:21 | 1024×2384 | 2048×4776 | 4096×9552 |

### 视频生成（1K / 2K）

| 比例 | 1K | 2K |
|------|------|------|
| 1:1 | 1024×1024 | 2048×2048 |
| 16:9 | 1816×1024 | 3640×2048 |
| 9:16 | 1024×1816 | 2048×3640 |

## 错误处理

- **API 5xx 错误**（502/503/504/524）：自动重试 3 次，指数退避（3s/6s/12s）
- **连接超时**：自动重试 + 中文错误提示
- **Cloudflare 错误页**：自动解析为中文可读提示
- **CUDA OOM（服务器端）**：自动识别并给出降参数建议

## 技术架构

```
comfyui_agnes_ai/
├── __init__.py              # 插件入口，注册 7 个节点
├── config.yaml              # 默认配置
├── requirements.txt         # 依赖
├── README.md                # 本文档
├── api/
│   └── __init__.py          # AgnesClient API 封装（Chat / Image / Video）
├── nodes/
│   ├── __init__.py
│   ├── api_key_config.py    # API Key 持久化节点
│   ├── llm_chat.py          # LLM 对话
│   ├── image_reverse.py     # 图像反推
│   ├── text2img.py          # 文生图
│   ├── img2img.py           # 图生图（多图）
│   ├── text2video.py        # 文生视频
│   └── img2video.py         # 图生视频（多图/关键帧）
└── web/js/                  # 前端扩展目录（预留）
```

## 更新日志

### v1.6.0 — 原生 VIDEO 类型输出
- 视频节点输出口支持 ComfyUI 原生 `VIDEO` 类型（v1.7+）
- 三级检测链：comfy_api VIDEO → VHS_VIDEOINFO → STRING
- 修复 `remixed_from_video_id` 字段名（API 实际返回的 URL 字段）
- 视频结果查询改为按 `video_id` 轮询，不再使用 `task_id`
- VIDEO 类型出错时 raise 而非返回字符串（避免下游 `SaveVideo` 崩溃）

### v1.4.0 — API 错误处理优化
- HTML 错误页（Cloudflare 5xx）自动解析为中文提示
- 5xx/429 自动重试 3 次，连接超时自动重试
- Chat / Image / Video 三个 API 统一使用重试机制

### v1.3.0 — 图片节点画质与分辨率
- `text2img` / `img2img` 新增 quality（1K/2K/4K）+ aspect_ratio（11种）
- 自动计算实际像素（对齐 8 的倍数）
- 新增 `resolution` 输出口

### v1.2.0 — 视频输出路径优化
- 视频从系统临时目录 → `ComfyUI/output/agnes_videos/`
- `generate_video()` 新增 `output_dir` 参数

### v1.1.0 — API Key 持久化
- 新增 `AgnesAPIKeyConfig` 节点，Key 保存到 `api_key_config.json`
- `api_key` widget 统一为空字符串，运行时从 config 自动加载

### v1.0.0 — 初始版本
- 7 个节点：API Key Config、LLM Chat、Image Reverse、Text-to-Image、Image-to-Image、Text-to-Video、Image-to-Video

## 注意事项

- 视频生成是异步任务，通常需要 2-6 分钟
- 免费 API 高峰期可能有排队（503）或 GPU OOM（500），降低画质/帧数可提高成功率
- 建议首次使用先测试文生图，确认 API Key 正常工作
- 多张图片同时生成会增加等待时间

## 许可证

MIT License


---

## 中文说明：Agnes API Key Config 配置节点

> 更新日期：2026-09-05（对照官方文档 agnes-2.5-flash / agnes-image-2.5-flash / agnes-video-2.5-flash）

### 集中配置（保存到 api_key_config.json，运行一次即生效）

| 字段 | 说明 |
|------|------|
| `base_url` | 自定义 API 接口地址。默认 `https://apihub.agnes-ai.com/v1`，国内可用 `https://apihub.agnes-ai.cn/v1`，也可填自建代理/中转 |
| `api_key` | 通用 / 聊天用 Key（也可用环境变量 `AGNES_API_KEY`） |
| `image_api_key` | 图片生成专用 Key（文生图/图生图节点使用），留空回退通用 Key |
| `video_api_key` | 视频生成专用 Key（文生视频/图生视频节点使用），留空回退通用 Key |
| 三个模型下拉框 | 选项来自 `GET /v1/models` 拉取缓存 + 内置默认；勾选"从 /v1/models 拉取模型列表"保存时刷新；可直接输入自定义模型名 |
| `refresh_models` | 保存时拉取最新模型列表（需刷新浏览器后下拉框出现新选项） |
| `clear_key` | 清除已保存的 Key 与模型配置（保留模型缓存） |

### 各节点参数说明（官方对齐）

**图片节点（Agnes Text-to-Image / Agnes Image-to-Image）**
- `quality`：分辨率档位 `1K / 2K / 3K / 4K`（官方推荐与 `ratio` 配合使用）
- `aspect_ratio`：官方支持 8 种 `1:1 / 2:3 / 3:4 / 4:3 / 3:2 / 9:16 / 16:9 / 21:9`
- 请求体自动使用 `size=档位 + ratio` 顶层参数、`extra_body.response_format="url"`、图生图 `extra_body.image`（不传 `tags`）
- 输出 `resolution` 为官方尺寸表对应像素（如 2K×16:9 → 2624x1472）

**视频节点（Agnes Text-to-Video / Agnes Image-to-Video）**
- 模型 `agnes-video-2.5-flash`（免费）自动使用新参数格式：`seconds`（4–12s）、`size="720P"`、`aspect_ratio`、`seed`、`mode`
- `aspect_ratio` 官方支持 6 种：`16:9 / 21:9 / 4:3 / 1:1 / 3:4 / 9:16`
- 图生视频模式对齐官方语义：
  - 首尾帧控制（keyframes）→ `mode="keyframe"` + `first_frame` / `last_frame`
  - 图片参考 → `mode="reference"` + `images`（最多 5 张）
- 轮询使用 `GET /agnesapi?video_id=...&model_name=...`（间隔 2s，官方建议 1-2s），完成后从 `metadata.url` 获取视频
- 模型 `agnes-video-v2.0`（旧版）保持 `num_frames(8n+1)/frame_rate/width/height` 参数格式不变

**对话节点（Agnes LLM Chat / Agnes Image Reverse Prompt）**
- `Agnes LLM Chat` 新增 **Thinking 模式开关**（`chat_template_kwargs.enable_thinking`），适合复杂推理/编码任务
