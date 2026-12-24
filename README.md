# PlugAlign · 腕部视觉插接 79 类合成数据与 Qwen3.5-2B Box

数据准备、训练、评测和服务统一使用**原版 2B Box**（`Qwen/Qwen3.5-2B`，`image-quad`）。输入插头接触安装面时的单帧腕部 RGB 图像，返回插头接触点 `plug`、[孔口正方形的投影四角](#孔口正方形训练) `socket_quad` 和对齐所需的偏航角 `yaw_deg`。孔心取两条对角线的交点。

原版 20k LoRA 在 79 类、15,000 张冻结合成盲测图上，**插头中心和孔心各 ≤3 px，且偏航误差 ≤3°** 的通过率为 **94.00%（14,100 张）**。这是视觉标记精度，不是实机插入成功率。

- **部署推理服务**：[本地启动与 HTTP 接口](serve/README.md)。已有基座和 LoRA 时，无需 Blender、数据集或云端环境。
- **接入机器人程序**：[给机器人程序 Agent 的独立接入说明](serve/ROBOT_INTEGRATION.md)，含坐标约定、毫米换算和验算样例。
- **查看选型依据**：[实验记录](EXPERIMENTS.md)包含 11 组训练、冻结盲测、孔心精度对比、典型错例及推理测速。

## 目录结构

~~~text
.
├── configs/                       # AMLT 云端作业脱敏模板（实际站点配置放 configs/local/，已 gitignore）
│   ├── synth_template.example.yaml          # 合成作业模板（供 synth/tools/make_jobs.py 使用）
│   ├── synth_mixed_79_p1.example.yaml       # 全量 79 类合成 Part 1（300k 训练 + 15k Dev 测试）
│   ├── synth_mixed_79_p2_parallel.example.yaml # Part 2 三路并行写同一批（300k 训练 + 15k 冻结盲测）
│   └── train_qwen35_79.example.yaml         # 原版 2B Box，600k 从头训练（LoRA r=64, alpha=128）
├── synth/                         # Blender 5.3.0 GPU Cycles 合成器（纯代码，零二进制入库）
│   ├── CONNECTORS.md              # 79 类连接器/钥匙资产与方向规则说明
│   ├── amlt/                      # 云端启动脚本（自动安装 Blender 并拉取/缓存资产）
│   ├── assets/
│   │   ├── fetch_assets.py        # 第三方夹爪网格与 HDRI/PBR 一键下载脚本
│   │   ├── hands/manifest.json    # 8 种机器人夹爪来源清单（MuJoCo Menagerie）
│   │   └── lighting/manifest.json # HDRI 与 PBR 材质来源清单（Poly Haven CC0）
│   ├── src/                       # 79 类插头/钥匙/载体/夹爪随机化/3D 邻孔占用核心代码
│   └── tools/                     # cloud_views.py, export_qwen.py, make_jobs.py 及 QA 校验工具
├── train/                         # Qwen3.5 DDP LoRA 训练、在线 Sim2Real 增强与本地评测
└── serve/                         # 极简本地 HTTP 推理服务（纯标准库 http.server + PyTorch）
    ├── README.md                  # 接口协议、图片格式约定与客户端调用说明
    ├── ROBOT_INTEGRATION.md       # 可单独转交给机器人程序 Agent 的接入说明
    └── server.py
~~~

## 1. 首次克隆后的本地渲染环境准备

以下步骤只用于本地渲染与 QA 验收：

~~~bash
# 1) 拉齐全部 77 个第三方资产（41 个夹爪网格 + 36 张 HDRI/PBR，约 82 MB）
python3 synth/assets/fetch_assets.py
python3 synth/assets/fetch_assets.py --check

# 2) 安装本地 Blender 5.3.0 至 .cache/blender/（云端 run.sh 会自动复用缓存）
export BLENDER_CACHE="$PWD/.cache/blender"
source synth/amlt/install_blender.sh

# 3) 宿主机辅助脚本依赖（用于 make_jobs.py / review_connectors.py）
pip install pyyaml pillow numpy
~~~

## 2. 数据资产规格（79 类终版）

- **资产覆盖：** **79 类插头**（原 17 类 + 新增 60 类 + 宽体光模块 `QSFP28` + 单面锯齿钥匙 `PinKey`）、**18 种载体**（含双排叠层光笼 `optical_switch`、国产纯白五孔排插 `cn_strip`、多口 `usb_hub`、欧标门锁 `door_lock`、柜锁 `cabinet_lock` 等）、**8 种夹爪**，共 **8,130 条配方**（训练 `7,397` / 测试 `732` / 固定实验 `1`，**训练与测试零重叠**，原 17 类历史划分完整保留）。详见 [synth/CONNECTORS.md](synth/CONNECTORS.md)。
- **真机域随机化与防歧义：**
  - **夹爪材质随机化**（`synth/src/fingers.py`）：黑色/深色聚合物占主力（`56%`），覆盖哑光白/象牙白 3D 打印（`18%`）、银铝/浅灰（`16%`）及彩色工业件（`10%`），带微纹理法线；
  - **正拍视角加权**（`synth/src/devices.py`）：相机相对夹爪正面偏角 `<10°` 约占 `50%`，`10°–35°` 占 `35%`，`35°–65°` 占 `15%`；
  - **3D 邻孔占用与实体遮挡**（`synth/src/neighbors.py`）：多孔载体随机 `20%–80%` 邻孔预插满光模块/网线/充电头/U 盘与弯折线缆，严格零穿模；
  - **最近空闲孔严格校验**（`synth/tools/export_qwen.py`）：目标空闲孔在三维接触面严格领先 >= 1.0 mm 且在二维像平面严格领先 >= 3.0 px；**25 类**易遮挡接口（含 `QSFP28`、`PinKey`）强制检查定位键与双夹指可见性。

## 3. 云端数据合成与 Qwen3.5 训练（AMLT）

> **隐私与站点配置约定：** 仓库内 `configs/*.example.yaml` 均已脱敏。首次使用时，请将模板复制到被 `.gitignore` 忽略的 `configs/local/` 下，并替换 `<TARGET_CLUSTER>`、`<WORKSPACE_NAME>`、`<CONTAINER_REGISTRY>`、`<STORAGE_ACCOUNT>`、`<STORAGE_CONTAINER>` 与 `<MANAGED_IDENTITY_RESOURCE_ID>`（同时将 `code.local_dir` 调整为 `$CONFIG_DIR/../../synth` 或 `$CONFIG_DIR/../../train`）。

~~~bash
az login
az account set -s <AZURE_SUBSCRIPTION_ID>

# Part 1: 300k train + 15k dev test -> /mnt/exp/dataset_insert_direction/mixed_79/
micromamba run -n amlt amlt run configs/local/synth_mixed_79_p1.yaml dataset_mixed_79_p1 -y

# Part 2: 三路并行 +300k train + 15k frozen blind test -> mixed_79_p2/
micromamba run -n amlt amlt run configs/local/synth_mixed_79_p2_parallel.yaml dataset_mixed_79_p2_fast -y

# 两批各有 1,000 个 train 包和 50 个 test 包后，提交 600k 从头训练（LoRA r=64, alpha=128）
micromamba run -n amlt amlt run configs/local/train_qwen35_79.yaml train_insert_direction_mixed_79_box_2b_r64 -y
~~~

| Azure 原始数据目录（`dataset_insert_direction/` 下） | `train_0000.tar` – `train_0999.tar` | `test_0000.tar` – `test_0049.tar` |
| --- | --- | --- |
| `mixed_79/` | 300,000 张 | 15,000 张 Dev |
| `mixed_79_p2/` | 300,000 张 | 15,000 张冻结盲测，仅独立评测使用 |

每包 300 张，配套 `.tar.sha256`。第二批的三个合成作业用 `--train-shard-start 0 / 334 / 667` 分别写入 `0000–0333`、`0334–0666`、`0667–0999`，仅第一个作业生成测试包。两批内部的训练图片都从 `300000.png` 连续编号到 `599999.png`。例如 `train_0334.tar` 的首图是 `cloud_views/train/0334/images/400200.png`，同包的 `metadata/row_400200.json` 和 `truth.jsonl` 指向该图。两批解包时分别放在 `part_0/`、`part_1/` 下，不要直接叠放。

- **训练输入：** `--tar-dir <mixed_79> --extra-tar-dir <mixed_79_p2> --test-only-from-first`。只解包 2,050 个分包，第二批的 50 个测试包不进入训练节点的解包目录。
- **清单缓存：** [prepare_qwen_dataset.py](train/prepare_qwen_dataset.py) 从 `truth.jsonl` 生成 `image-quad-v2` 清单，缓存到 `dataset_insert_direction/mixed_79_600k/two_parts/qwen_image_quad_v2/`。固定提示和标签不变，去掉位移字段，保留原始浮点真值及可用的孔口可见比例。单包 QA 导出也使用同一份标签生成逻辑。
- **独立盲测：** 只用第二批 `mixed_79_p2/test_*.tar` 的 50 个分包（15,000 张），不参与选模。参见[本地评测](#本地评测原版-2b-box)。
- **续训：** 新训练写入 `exp/two_parts/train_insert_direction_mixed_79_box_2b_r64/`。[训练程序](train/train_qwen35.py) 校验清单 SHA-256、超参数和评分规则。`--resume auto` 自动恢复匹配的检查点；`never` 要求新目录，`required` 要求有可恢复的检查点。不要在旧实验目录中按新规则续训。

### 孔口正方形训练

[训练模板](configs/train_qwen35_79.example.yaml) 从原始基座训练 LoRA（r=64、alpha=128、dropout=0.05）。8×A100-40GB，Premium / High，每卡 8 张，全局批量 64，关闭梯度检查点，评测每卡 48 张。学习率 `1e-4`，预热 400 步、余弦退火至 20,000 步，每 2,000 步保存与评测。在线增强为原图、轻、中、重 25% / 45% / 20% / 10%。[固定提示](train/box_task.py)在图片前，关闭 thinking，最多生成 96 tokens。

图像角序的 HDMI 标签示例：

```json
{"plug":[456,670],"socket_quad":[[321,864],[659,853],[568,652],[313,651]],"yaw_deg":-43}
```

- 正方形位于接触平面，以插合轴为中心，包住当前插头需要的孔口、键槽和卡扣入口，不含外圈、螺钉或邻孔。[各类边长](train/socket_quad.py)来自合成模型的倒角前轮廓，按插头类别选取，单位 mm。边长仅作几何换算，不是模型输出。
- 图像左上角为 `(0,0)`、右下角为 `(1000,1000)`，出画角点不裁剪。照片角序为**左下 → 右下 → 右上 → 左上**。在整数网格上比较逆时针环的四种循环移位，选到照片四角的总平方距离最小者；平局优先选择更靠上、再靠左的左上角。几何增强后重新匹配。

### 视觉评测与选模

[共用评分代码](train/box_eval.py) 将网格坐标按实际图像宽高分别还原为像素（标准输入为 640×480），与未取整的真值比较。只计算视觉指标，不做毫米反投影或相对平移评分。

| 指标 | 判定 | 原版 20k 冻结盲测 |
| --- | --- | ---: |
| `pass_plug_3px` | 插头接触轴心的欧氏距离 ≤3 px | 96.20% |
| `pass_socket_3px` | 预测对角线交点到真值孔心的欧氏距离 ≤3 px | 97.29% |
| `pass_centers_3px` | 两点分别通过，不允许误差相抵 | 94.63% |
| `pass_yaw_3deg` | 相对偏航的绝对误差 ≤3°，不按 90° 取模 | 99.32% |
| **`pass_centers_3px_3deg`** | **两点和偏航全部通过** | **94.00%** |

新训练按完整 Dev 集上未舍入的联合通过率选择 `best.json`。仅当结果完全相同时，比较固定增强的 Stress 子集（默认 1,580 张）上的同一指标；仍相同则保留较早检查点。`--stress-eval-samples 0` 关闭 Stress。通过率始终以全部样本为分母；格式错误、无效框不能通过联合判定。每项误差统计只使用该项可测样本。

**诊断项不参与选模：**

- `quad_edge_err_deg` 比较原图像素坐标下的对应边方向，取四条边无向夹角（0°–90°）的平均值。枚举四种共同循环移位，平均值最小者优先；平局取最小的最大单边夹角 `quad_edge_max_err_deg`。
- `quad_center_edge_counts` 以孔心 ≤3 px、平均夹角 ≤3° 分为 `both_pass`、`edge_pass_center_fail`、`center_pass_edge_fail`、`both_fail`、`unscorable`。边方向不是插头偏航。
- `pass_quad_5px` 仅作角点对照：四种循环起点中只要有一种使四角均 ≤5 px 即通过，不反转绕向。`quad_max_err_px` 为最小的最大角点误差。
- 单列中心误差 >10 px、偏航误差 >45° 的数量。按类别、视角、初始像素间距、偏航区间、邻孔占用及孔口可见比例（有标注时）分组；另看间距 <10 px 和真值偏航绝对值 ≥44° 的样本。

## 4. 本地 Blender 验收与本地 LoRA 评测

~~~bash
# 本地 Blender 几何、夹持与只读分包验证（按需设置 CUDA_VISIBLE_DEVICES=0）
BLEND="${BLENDER_EXE:-.cache/blender/blender-5.3.0-linux-x64/blender}"
CUDA_VISIBLE_DEVICES=0 "$BLEND" -b -t 5 --python-exit-code 1 -P synth/tools/check_connector_meshes.py -- --mounts --plug QSFP28 PinKey --out /tmp/meshes.json
CUDA_VISIBLE_DEVICES=0 "$BLEND" -b -t 5 --python-exit-code 1 -P synth/tools/check_grips.py -- --plug QSFP28 PinKey --out /tmp/grips.json
python3 synth/tools/export_qwen.py <分包目录> --verify-only
~~~

### 本地评测原版 2B Box

**重新推理：** 把待测的 `test_*.tar` 及对应的 `.tar.sha256` 放在 `local_eval/test_shards/`，从仓库根目录运行。默认基座和 LoRA 与服务一致。

~~~bash
micromamba run -n cogact python train/prepare_qwen_dataset.py \
  --tar-dir local_eval/test_shards --work-dir local_eval/box_eval_work \
  --min-train 0 --min-test 1

micromamba run -n cogact python train/eval_local.py \
  --gpus 1 \
  --test-jsonl local_eval/box_eval_work/test_qwen.jsonl \
  --image-root local_eval/box_eval_work --out-dir local_eval/box_eval_report
~~~

`--gpus 1` 使用单卡；多卡结果按清单顺序还原。默认逐批完整预填充。复现服务的单帧加速路径时加 `--batch-size 1 --prefix-cache --cuda-graph`。报告记录运行模式，单帧计时跳过每卡前 3 张。

**只复算评分：** 不加载模型，不需要 GPU 或图片。脚本重新解析原始回答，使用逐帧浮点真值；缺少分辨率的原版归档按 640×480 处理并核对标签。输出目录必须和输入归档分开。

~~~bash
micromamba run -n cogact python train/eval_local.py \
  --predictions-jsonl local_eval/mixed_79_box_2b_r64_blind15k/eval_predictions.jsonl \
  --out-dir local_eval/box_pixel_eval_15k
~~~

`eval_report.json` 包含总体与分组精度、互斥错误分类和最差样本；`eval_predictions.jsonl` 保留原始回答、真值和逐帧诊断。提供 `--image-root` 且有主指标失败时生成 `failure_cases.png`（绿为真值、红为预测，圆圈为插头、方框为孔心）。

## 5. 本地推理服务（原版 2B Box）

在已缓存基座和权重的推理机上，从仓库根目录运行。[server.py](serve/server.py) 不传参数就会加载 `Qwen/Qwen3.5-2B`，合并 `local_eval/mixed_79_box_2b_r64_step020000_lora`，使用 `image-quad` 提示并预热。

~~~bash
micromamba run -n cogact python serve/server.py
~~~

已激活 `cogact` 时直接运行 `python serve/server.py`。默认在 CUDA 上开启前缀缓存和 CUDA Graph；需要对照未加速的推理结果时加 `--no-prefix-cache --no-cuda-graph`。

另开终端验证，跨机调用时把 `127.0.0.1` 换成推理机的局域网地址。先确认 `/health` 中的 `task` 为 `image-quad`，再上传 640×480 的腕部图片：

~~~bash
curl -fsS http://127.0.0.1:18000/health
curl -fsS http://127.0.0.1:18000/predict -H 'Content-Type: image/png' --data-binary @frame.png
~~~

参数、响应示例和实测延迟见[服务说明](serve/README.md)。从四角解算平面位移并映射到机器人坐标系，见[机器人接入说明](serve/ROBOT_INTEGRATION.md)。
