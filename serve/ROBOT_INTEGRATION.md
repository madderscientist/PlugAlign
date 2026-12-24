# PlugAlign 原版 2B Box：机器人程序接入说明

**给机器人程序 Agent 的任务：** 将单帧腕部图像接入 HTTP 服务，得到插头接触点、目标孔心、接触平面内的平移校正量和偏航校正角。先实现只读观测、叠图和离线验算，再接入已有的标定与运动控制模块。**服务不直接输出机器人动作，也不判断是否可以插入。**

机器人端不需要模型权重、PyTorch 或 PlugAlign 仓库。本文包含独立的 OpenCV 换算示例和两组测试数据。

## 1. 接口与联调

推理机从 PlugAlign 仓库根目录运行 `micromamba run -n cogact python serve/server.py`，默认加载 2B Box 并开启 CUDA Graph。机器人端将服务地址做成配置；跨机时将下面的 `127.0.0.1` 换成**推理机**的局域网 IP。服务没有鉴权，仅在可信网络内调用。

```bash
BASE_URL=http://127.0.0.1:18000
curl -fsS "$BASE_URL/health"
curl -fsS "$BASE_URL/predict" -H 'Content-Type: image/png' --data-binary @frame.png
```

- **`GET /health`**：首次连接或重连时检查 `status == "ok"`、`task == "image-quad"`、`model_id == "Qwen/Qwen3.5-2B"`，默认 `lora_dir` 的末级目录为 `mixed_79_box_2b_r64_step020000_lora`。不要仅根据 JSON 字段识别模型。
- **`POST /predict`**：请求体是一张 PNG 或 JPEG 的文件字节，带 `Content-Length`，上限 32 MiB。不是原始像素数组、JSON 或 Base64。OpenCV 可用 `cv2.imencode(".png", frame_bgr)`，检查编码成功后将 `buf.tobytes()` 作为请求体。不要把帧号、类别、文字提示拼进图片或请求体。
- **`200 OK`**：响应直接是下方对象，无 `data` 外层。`X-Latency-Ms` 只计模型处理耗时，不包含网络、排队或图片文件解码。服务不返回置信度、目标编号、深度、接触状态或插入成功标志。

```json
{"plug":[474,548],"socket_quad":[[357,576],[585,622],[646,496],[452,467]],"yaw_deg":-10}
```

| 字段 | 含义 |
| --- | --- |
| `plug` | 插头接触端的轴心投影，两个整数，均在 `[0,1000]` 内。不是夹爪中心或腕部 TCP。 |
| `socket_quad` | 孔口物理正方形投影的四个整数点，按上传图的**左下 → 右下 → 右上 → 左上**排列。保留返回顺序，允许角点小于 0 或大于 1000，不能裁剪。没有 `socket` 字段。 |
| `yaw_deg` | **插头为对齐插孔还需旋转的相对角度**，整数度，范围 `[-45,45]`。从面板外侧正视插孔，逆时针为正。不是框边角度，也不是机器人绝对偏航。 |

## 2. 取图前提

1. 用于插头尖端接触或紧贴面板、接触点和孔口近似共面时的精对齐。若仍有明显离面高度，单帧反投影会产生视差，不能把结果当作可靠的毫米位移。轴向距离、倾斜和接触力由机器人端另行判断。
2. 上传 **640×480** 的正常彩色图。保持夹爪、插头尖端、目标孔及定位特征可见；夹爪和插头尾部在上，尖端朝下，插头轴投影相对竖直向下偏角尽量不超过 30°。倒装相机先旋转 180°，不要镜像。宽屏先裁到 4:3 再等比缩放，不要拉伸。
3. 记录实际去畸变、旋转、裁剪与缩放。**所有返回点都相对于上传图**，不是相机原图。叠加到原图或使用原相机内参时须逆变换。旋转画面 180° 不改变相对偏航，但会改变平移参考轴。
4. 训练目标是与手中插头匹配且最近的空孔，不是上层指定的任意孔位。多孔面板请用任务已知位置或目标区域核对孔心；无法排除邻孔时，不接受本帧。带键插头还需保持夹持朝向一致。

## 3. 从四角恢复孔心与毫米位移

图像原点在左上，像素向右、向下为正。用上传图**宽、高分别换算**：`u = x * W / 1000`，`v = y * H / 1000`，不取整。孔心 `socket_px` 是两条对角线的交点，不是四点平均值。`delta_px = socket_px - plug_px` 仅用于图像诊断，不能乘一个固定比例当作毫米。

**尺度由机器人端提供。** `side_mm` 是接触平面内，以插合轴为中心、包住功能孔口和键槽入口的正方形边长，不是插头外壳宽度、对角线或图中框宽。按**手中插头类型**查表并核对实物；示例：`USB-A` 12.42、`USB-C` 8.72、`HDMI` 14.352、`DE9` 18.81，单位 mm。边长未知时仅提供像素观测，不猜尺度。

有 PlugAlign 源码时，只做像素标记可直接用 [train/socket_quad.py](../train/socket_quad.py) 中的 `quad_center(quad_px)`。需要机器人端换算时用 `OPENING_SIDE_MM`（79 类）和 `recover_alignment(plug_px, quad_px, side_mm)`。只有本文时，可用下面的等价实现。输入是上面的响应对象，不需要相机内参来求平面内的相对位移。

```python
import cv2
import numpy as np

def decode_box(pred, width, height, side_mm):
    size = np.array([width, height], dtype=float)
    tip = np.asarray(pred["plug"])
    quad = np.asarray(pred["socket_quad"])
    yaw = pred["yaw_deg"]
    if (tip.shape != (2,) or quad.shape != (4, 2)
            or tip.dtype.kind not in "iu" or quad.dtype.kind not in "iu"
            or np.any((tip < 0) | (tip > 1000))
            or type(yaw) is not int or not -45 <= yaw <= 45):
        raise ValueError("Invalid image-quad prediction")
    if not np.isfinite(side_mm) or side_mm <= 0:
        raise ValueError("Missing or invalid opening side")

    tip_px = tip * size / 1000
    quad_px = (quad * size / 1000).astype(np.float32)
    if not cv2.isContourConvex(quad_px) or cv2.contourArea(quad_px, oriented=True) >= 0:
        raise ValueError("Invalid quadrilateral or winding")

    # 平面坐标 Y 向上，按 BL、BR、TR、TL 建立平面到上传图的单应变换。
    square = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    H = cv2.getPerspectiveTransform(square, quad_px)
    H /= H[2, 2]
    socket_px = H[:2, 2]
    G = np.linalg.inv(H)
    p = G @ np.r_[tip_px, 1.0]
    if p[2] <= 0 or not np.all((socket_px >= 0) & (socket_px <= size)):
        raise ValueError("Invalid projection")

    # 从插头点指向孔心，再按孔心处图像右向的反投影定轴。
    correction = -p[:2] / p[2] * (side_mm / 2)
    x, y = G[:2, 0] / np.linalg.norm(G[:2, 0])
    delta_image_mm = np.array([[x, y], [-y, x]]) @ correction
    if not np.isfinite(delta_image_mm).all():
        raise ValueError("Non-finite correction")
    return socket_px.tolist(), delta_image_mm.tolist(), yaw
```

**验算（固定 JSON，宽 640、高 480，数值容差 0.001）：**

| 样例 | `side_mm` | `socket_px` | `delta_image_mm` | `yaw_deg` |
| --- | ---: | --- | --- | ---: |
| 第 1 节的 DE9 | 18.81 | `[325.980, 256.238]` | `[+2.792, +2.150]` | −10 |
| 下方 USB-A，两个角出画 | 12.42 | `[366.567, 253.581]` | `[+1.995, −1.005]` | +30 |

```json
{"plug":[470,473],"socket_quad":[[451,1180],[1051,667],[644,147],[158,408]],"yaw_deg":30}
```

DE9 的 `plug_px = [303.36, 263.04]`，像素差为 `[+22.620, −6.802]`，毫米向量却是右、上都为正。将同一框循环移动起点，毫米结果应保持不变；反转绕向或重复顶点应报错。这里测试的是换算，不要求重新推理逐字复现同一 JSON。

## 4. 映射到机器人坐标系

`delta_image_mm = [dx, dy]` 表示**插头接触轴心移到目标孔心**所需的平面位移。正 X 是孔心处图像向右在接触平面上的反投影；正 Y 与其垂直、朝画面上方。它不是像素轴、相机三维 XY、工具 XY 或机器人基座 XY。不要再次翻转 `dy`，也不要按 `yaw_deg` 再旋转这个向量。

- 用采集时刻的腕部位姿、手眼标定和面板平面确定基座系下的单位向量。令 `n` 为面板指向插头一侧的外法向，`e_x` 为孔心与其右侧一点的成像射线在面板上两个交点之差（右减中心）归一化后的向量，`e_y = n × e_x`。射线要计入第 2 节的图像预处理。
- 基座系平移校正为 `dx * e_x + dy * e_y`，单位 mm；接口若用米再除以 1000。偏航按右手定则绕 `n`，接口若用弧度则乘 `π/180`。若控制器旋转正轴与 `n` 反向，角度取反。TCP 不在接触轴心时，旋转会带来额外平移，需补偿旋转中心或旋转后重新取图。
- 不知道外参、面板方向、实际尺度或 TCP 偏置时，先输出观测和叠图，不假定机器人轴向。新接入先用已知位姿的记录验证左右、上下和正负偏航，再由原有控制器决定是否采用。

## 5. 丢帧与验收

- **一次只等一帧。** 推理串行，RTX 4090 开启 CUDA Graph 后单帧中位数约 528 ms。保留采集时间、帧号及对应位姿；等待期间丢弃积压旧帧。结果到达时若已过期、机械臂已移动或目标改变，丢弃并重新取图。不要将 HTTP 调用放入高频力控循环。
- **失败不等于零误差。** 超时、非 200、解析或几何异常均记录原因并拒用本帧，不复用上次校正。`400/411/413` 检查编码、长度与大小，`404` 检查路径；`502 invalid_model_output` 的 `raw` 仅供排查，不能继续当预测用。
- **重点检查接近 ±45° 的反号。** 合成盲测中有 41 帧偏航误差超过 45°，其中 39 帧的孔心和边方向仍合格。正方形的 90° 对称性不代表插头可转 90° 插入。遇到偏航符号跳变、孔位跳变或定位键不可辨时暂停采用结果，重新观测或独立核验。
- **交付验收**：通过两组固定样例、错误任务、退化框、超时和过期帧测试；叠图显示插头点、四边、孔心及插头到孔心的箭头。联调确认前只记录建议校正量，不自动下发运动。保留机器人原有的限位、力控、急停和插入判据。
