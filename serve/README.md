# PlugAlign 本地推理服务 · 原版 2B Box

[server.py](./server.py) 默认加载[原版 2B Box](../EXPERIMENTS.md)（20k，`image-quad`）。每次上传一张腕部图片，服务只返回 `plug`、`socket_quad`、`yaw_deg`。**孔心和毫米位移由客户端计算**。对接机械臂时可单独转交[机器人程序 Agent 接入说明](./ROBOT_INTEGRATION.md)。

## 1. 启动服务

在推理机的仓库根目录运行。已激活 `cogact` 时只需 `python serve/server.py`，无需模型或加速参数。

```bash
micromamba run -n cogact python serve/server.py
```

启动时合并 LoRA、加载[训练时的提示](../train/box_task.py)并预热，完成后才监听端口。权重不随 Git 分发：

- 默认 LoRA 相对仓库根目录定位。缺少目录时启动报错，不会退回未微调的基座。显式传 `--lora-dir` 可替换权重。
- 未显式配置 Hugging Face 缓存时，若仓库的 `.cache/huggingface/hub/` 中已有 2B 模型配置，服务从该缓存离线加载基座。否则按 Hugging Face 的常规设置加载。显式配置 `HF_HOME` 或 `HF_HUB_CACHE` 时可另设 `HF_HUB_OFFLINE=1` 禁止联网。
- 指定其他 `--model-id`（例如已合并的 2B Box 模型目录）时，不会自动附加原版 LoRA。服务只支持照片角序的 `image-quad` 契约。

### 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model-id` | `Qwen/Qwen3.5-2B` | 与 LoRA 匹配的基座 |
| `--lora-dir` | `local_eval/mixed_79_box_2b_r64_step020000_lora` | 包含适配器、处理器和分词器 |
| `--device` | `cuda:0` | 推理设备，CUDA 使用 BF16，CPU 使用 FP32 |
| `--host` | `0.0.0.0` | 服务没有鉴权，仅在可信网络开放；仅本机调试可设为 `127.0.0.1` |
| `--port` | `18000` | 监听端口 |
| `--max-new-tokens` | `96` | 四角任务的最大生成 token 数 |
| `--prefix-cache` / `--no-prefix-cache` | 开 | 跨帧复用固定文本的注意力 KV 和 Gated DeltaNet 状态；关闭后仍保留单帧生成内部缓存 |
| `--cuda-graph` / `--no-cuda-graph` | 默认 2B 基座在 CUDA 上开 | 重放单 token 解码；CPU 或其他模型路径默认关闭 |
| `--no-warmup` | 不传 | 启动时用空图预热，开启 CUDA Graph 时使用 640×480 |

---

## 2. HTTP 接口规格

### `GET /health`

在另一个终端执行 `curl -fsS http://127.0.0.1:18000/health`。确认基座、LoRA 和 `task` 匹配后再发图。

**无参数启动的响应（`200 OK`）：**

```json
{
  "status": "ok",
  "device": "cuda:0",
  "model_id": "Qwen/Qwen3.5-2B",
  "lora_dir": "local_eval/mixed_79_box_2b_r64_step020000_lora",
  "task": "image-quad",
  "prefix_cache": true,
  "cuda_graph": true
}
```

### `POST /predict`

单帧视觉对齐推理接口。发送编码后的图片，不发送 JSON、Base64 或提示词。必须携带 `Content-Length`，单次请求体上限为 **32 MiB**。

#### 请求格式（二选一）

1. **原始图片二进制流（推荐，最简单）**
   * `Content-Type`：`image/png`、`image/jpeg` 或 `application/octet-stream`（任何非 `multipart/form-data` 类型均按原始图片字节解码）
   * Body：图片文件的原始字节
2. **`multipart/form-data` 表单上传**
   * `Content-Type`：`multipart/form-data; boundary=...`
   * 任意文件字段（如字段名 `image` 或 `file`），服务端自动提取第一个带文件名或 `image/*` 类型的表单部分

#### 成功响应（`200 OK`）

* **响应头**：
  * `Content-Type: application/json; charset=utf-8`
  * `X-Latency-Ms`：处理器编码、模型推理及文本解码耗时，单位 ms，不含排队、网络或图片文件解码。
* **响应体**（原版 2B Box，开启 CUDA Graph，640×480 的 DE9 第 307660 帧单次推理示例）：

```json
{"plug":[474,548],"socket_quad":[[357,576],[585,622],[646,496],[452,467]],"yaw_deg":-10}
```

`image-quad` 按上传图像的**左下、右下、右上、左上**排列。服务端按整框与照片四角的总平方距离选择循环起点。客户端保持原顺序，不按单点的横纵坐标重新排序。

#### 错误响应

| HTTP 状态码 | `error` 字段 | 触发原因 |
| --- | --- | --- |
| `400` | `invalid_image` / `empty_body` / `invalid_content_length` | 请求体为空、`Content-Length` 非法，或载荷无法被 Pillow 解码为图片 |
| `404` | `not_found` | 请求路径不是 `GET /health` 或 `POST /predict` |
| `411` | `missing_content_length` | 缺少 `Content-Length` 请求头（不支持 `Transfer-Encoding: chunked`） |
| `413` | `payload_too_large` | 请求体超过 32 MiB |
| `502` | `invalid_model_output` | 字段或范围不符合所选任务，或四角绕向、凸性、投影或中心位置无效；附带 `"raw"` 原始文本，客户端应丢弃该帧 |

---

## 3. 图片格式与输入约定（客户端负责）

服务端将上传图片解码为 RGB，再交给 Qwen 配套处理器，不额外裁剪、旋转或矫正画面。客户端发图前需满足以下约定：

1. **编码格式与色彩空间**
   * 支持 `PNG`、`JPEG`、`BMP`、`WEBP` 等常见格式（推荐 **PNG** 或质量 $\ge 90$ 的 **JPEG**）。
   * 若上传灰度图或带透明通道的 RGBA 图，服务端会转为 3 通道 RGB；**请勿发送 BGR 字节顺序的已编码图像**（使用 OpenCV `cv2.imencode(".png", bgr_img)` 编码出的标准 PNG/JPEG 是正确的，直接把原始 RGB 数组当 BGR 编码会导致通道反转）。
2. **分辨率与宽高比**
   * 模型训练与在线增强均以 **$640 \times 480$（$4:3$）** 为基准。
   * 若相机原生分辨率为 $16:9$（如 $1280 \times 720$），应**先按中心或目标区域裁剪成 $4:3$，再等比缩放到 $640 \times 480$**；不要直接拉伸压扁成 $4:3$（会引入纵横比畸变并导致 `yaw_deg` 偏差）。
   * 请勿直接上传 $1080\text{p}$/4K 原图，否则视觉 token 数量大幅增加，推理延迟和显存占用会明显升高。
3. **相机画面朝向（关键）**
   * 训练数据强制约定：**夹爪与插头尾部在图像上方（$-y$），插头尖端与插座安装面在图像下方（$+y$）**，且夹爪主轴与图像竖直向下方向夹角 $\le 30^\circ$。
   * 若腕相机倒装，实际旋转画面 180° 再上传，不要镜像或只改 EXIF。像素和毫米轴都以上传图为准。原图叠加时对所有点逆变换；若直接在上传图上解算，则用对应的轴映射，不再重复翻转。画面旋转 180° 不改变 `yaw_deg`。
4. **物理前提**
   * 适用于**插头尖端已接触或紧贴安装面板（$z \approx 0$）**时的精对齐阶段；离面板过远时透视视差会影响定位精度。

---

## 4. 输出字段与坐标换算

| 字段 | 类型与范围 | 含义 |
| --- | --- | --- |
| `plug` | `[int, int]`，$[0, 1000]$ | 插头接触尖端中心在归一化 $1000 \times 1000$ 网格上的 `[x, y]` |
| `socket_quad` | 四组 `[int, int]` | 接触平面上孔口正方形的投影。出画角点可小于 0 或大于 1000，不能裁剪 |
| `yaw_deg` | `int`，$[-45, 45]$ | 使插头与插座对齐所需的平面内旋转角（单位：度） |

* **图像坐标系**：原点位于左上角，$+x$ 向右，$+y$ 向下。
* **换算回上传图像像素坐标**（设上传图像宽 $W$、高 $H$）：
  $$x_{\text{px}} = \frac{x}{1000} W, \quad y_{\text{px}} = \frac{y}{1000} H, \quad \Delta_{\text{px}} = \text{socket}_{\text{px}} - \text{plug}_{\text{px}}$$
* **`yaw_deg` 正负号**：从面板外侧正视插孔，插头为对齐插孔所需的**逆时针旋转为正**。这是相对校正角，不是框边倾角或机器人绝对姿态。

孔心 `socket_px` 是框的两条对角线交点，不取四顶点均值。只需孔心时使用 [quad_center](../train/socket_quad.py)。已知**手中插头**的类别和对应孔口正方形边长时，可用同一模块的 `recover_alignment` 计算从插头接触点指向目标孔心的平面位移。两者都传入已恢复宽高比例的上传图像素坐标。

`delta_image_mm` 的正 X 是孔心处图像右向在接触平面上的反投影，正 Y 是平面内与其垂直的上向，区别于向下的像素 Y。循环改变角点起点不影响该位移。它不是机器人基座或工具坐标，不能直接作为运动指令。

---

## 5. 客户端调用示例

### `curl`

```bash
# 健康检查（跨机调用将 127.0.0.1 替换为服务端局域网 IP）
curl -s http://127.0.0.1:18000/health

# 方式 1：直接发送图片原始字节流
curl -s -X POST http://127.0.0.1:18000/predict \
  -H "Content-Type: image/png" \
  --data-binary @frame.png

# 方式 2：multipart/form-data 上传
curl -s -X POST http://127.0.0.1:18000/predict \
  -F "image=@frame.png"
```

### Python：用本地 DE9 样例验证服务和毫米换算

从仓库根目录运行，样例使用推理机保留的原图。换成相机帧时，尺寸按实际上传图读取，类别和边长也须按实物配置。

```python
import json
from pathlib import Path
import urllib.request

from PIL import Image
from train.socket_quad import OPENING_SIDE_MM, recover_alignment

frame = Path("local_eval/mixed_79_box_2b_r64_blind15k/box_examples/DE9_307660_raw.png")
with Image.open(frame) as image:
    width, height = image.size
req = urllib.request.Request(
    "http://127.0.0.1:18000/predict",
    data=frame.read_bytes(),
    headers={"Content-Type": "image/png"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=5) as resp:
    res = json.load(resp)
    latency_ms = float(resp.headers["X-Latency-Ms"])

def pixels(point):
    return [point[0] * width / 1000, point[1] * height / 1000]

socket_px, delta_image_mm = recover_alignment(
    pixels(res["plug"]), [pixels(p) for p in res["socket_quad"]],
    OPENING_SIDE_MM["DE9"],
)
print(socket_px, delta_image_mm, res["yaw_deg"], latency_ms)
```

对第 2 节的固定 JSON，孔心约 `(325.980, 256.238)` px，平移约 `(+2.792, +2.150)` mm，偏航 `−10°`。这是换算校验值，不要求不同推理环境生成逐字相同的 JSON。

### OpenCV + `requests`（机器人相机帧直传）

```python
import cv2
import requests

ok, buf = cv2.imencode(".png", bgr_frame_640x480)
if not ok:
    raise ValueError("PNG encoding failed")
r = requests.post(
    "http://127.0.0.1:18000/predict",
    data=buf.tobytes(),
    headers={"Content-Type": "image/png"},
    timeout=5,
)
r.raise_for_status()
res = r.json()  # image-quad 返回 plug、socket_quad 和 yaw_deg
```

---

## 6. 并发与性能提示

* 模型推理串行执行。[生成器](../train/qwen_inference.py) 只复用图片前的固定文本（图像角序 202 tokens），不接续上一帧的图像或答案。相机端建议只保留最新帧，不要让旧请求排队。
* CUDA Graph 只加速单帧贪心解码；每次都从当前帧重新装入注意力 KV、卷积和循环状态。默认用 640×480 空图预热，超过已捕获序列容量时重新捕获。要复现完整预填充路径，传 `--no-prefix-cache --no-cuda-graph`。

RTX 4090、BF16、Transformers 5.12.1、PyTorch 2.14、SDPA、Gated DeltaNet 使用 PyTorch 实现。表中为 24 张 640×480 Dev 图预热后与 `X-Latency-Ms` 同口径的中位数（ms），双开关下 P95 为 **535.45 ms**。

| 模型与任务 | 完整预填充 | 仅前缀复用 | 前缀复用 + CUDA Graph | 总耗时降幅 |
| --- | ---: | ---: | ---: | ---: |
| **2B Box `image-quad`** | **1583.85** | **1573.17** | **528.13** | **66.7%** |

完整 JSON 的主要提速来自解码重放。原版 Box 的 24 帧中，完整预填充与双开关的回答均有效，但逐字一致的只有 9 帧。详见[实验记录](../EXPERIMENTS.md)。

BF16 分块和注意力计算路径变化可能改变贪心输出。小样本结果不代表精度等价或误差上限；正式比较应固定开关和运行环境。
