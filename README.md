# PlugAlign · 腕部视觉插接 79 类合成数据与 Qwen3.5-9B LoRA 训练

面向机器人腕部 RGB 相机的精密插孔视觉对齐流水线：输入插头接触安装面时的单帧腕部图像，预测 **Scheme B1** 紧凑 JSON（`{"plug":[x,y],"socket":[x,y],"yaw_deg":int}`，`image-last` 布局支持前缀 KV / Gated DeltaNet 缓存复用）。

## 目录结构

~~~text
.
├── configs/                       # AMLT 云端作业脱敏模板（实际站点配置放 configs/local/，已 gitignore）
│   ├── synth_template.example.yaml          # 合成作业模板（供 synth/tools/make_jobs.py 使用）
│   ├── synth_mixed_79_p1.example.yaml       # 全量 79 类合成 Part 1（300k 训练 + 15k Dev 测试）
│   ├── synth_mixed_79_p2_parallel.example.yaml # Part 2 三路并行合成（+300k 训练 + 15k 冻结盲测）
│   └── train_qwen35_79.example.yaml         # 全量 79 类 600k 从头训练（LoRA r=64, alpha=128 = 205M 参数）
├── synth/                         # Blender 5.3.0 GPU Cycles 合成器（纯代码，零二进制入库）
│   ├── CONNECTORS.md              # 79 类连接器/钥匙资产与方向规则说明
│   ├── amlt/                      # 云端启动脚本（自动安装 Blender 并拉取/缓存资产）
│   ├── assets/
│   │   ├── fetch_assets.py        # 第三方夹爪网格与 HDRI/PBR 一键下载脚本
│   │   ├── hands/manifest.json    # 8 种机器人夹爪来源清单（MuJoCo Menagerie）
│   │   └── lighting/manifest.json # HDRI 与 PBR 材质来源清单（Poly Haven CC0）
│   ├── src/                       # 79 类插头/钥匙/载体/夹爪随机化/3D 邻孔占用核心代码
│   └── tools/                     # cloud_views.py, export_qwen.py, make_jobs.py 及 QA 校验工具
└── train/                         # Qwen3.5-9B 8×A100 DDP LoRA 训练、在线 Sim2Real 增强与本地评测
~~~

## 1. 首次克隆后的本地环境准备

仓库本身为纯文本代码（`~520 KB`，无需 Git LFS）。克隆后执行以下两步即可在本地跑渲染与 QA 验收：

~~~bash
# 1) 拉齐全部 77 个第三方资产（41 个夹爪网格 + 36 张 HDRI/PBR，约 82 MB）
python3 synth/assets/fetch_assets.py
python3 synth/assets/fetch_assets.py --check

# 2) 安装本地 Blender 5.3.0 至 .cache/blender/（云端 run.sh 会自动复用缓存）
export BLENDER_CACHE="$PWD/.cache/blender"
source synth/amlt/install_blender.sh

# 3) 宿主机辅助脚本依赖（用于 make_jobs.py / review_connectors.py）
pip install pyyaml pillow
~~~

## 2. 数据资产规格（79 类终版）

- **资产覆盖：** **79 类插头**（原 17 类 + 新增 60 类 + 宽体光模块 `QSFP28` + 单面锯齿钥匙 `PinKey`）、**18 种载体**（含双排叠层光笼 `optical_switch`、国产纯白五孔排插 `cn_strip`、多口 `usb_hub`、欧标门锁 `door_lock`、柜锁 `cabinet_lock` 等）、**8 种夹爪**，共 **8,130 条配方**（训练 `7,397` / 测试 `732` / 固定实验 `1`，**训练与测试零重叠**，原 17 类历史划分完整保留）。详见 [synth/CONNECTORS.md](synth/CONNECTORS.md)。
- **真机域随机化与防歧义：**
  - **夹爪材质随机化**（`synth/src/fingers.py`）：黑色/深色聚合物占主力（`56%`），覆盖哑光白/象牙白 3D 打印（`18%`）、银铝/浅灰（`16%`）及彩色工业件（`10%`），带微纹理法线；
  - **正拍视角加权**（`synth/src/devices.py`）：相机相对夹爪正面偏角 `<10°` 约占 `50%`，`10°–35°` 占 `35%`，`35°–65°` 占 `15%`；
  - **3D 邻孔占用与实体遮挡**（`synth/src/neighbors.py`）：多孔载体随机 `20%–80%` 邻孔预插满光模块/网线/充电头/U 盘与弯折线缆，严格零穿模；
  - **最近空闲孔严格校验**（`synth/tools/export_qwen.py`）：目标空闲孔在三维接触面严格领先 >= 1.0 mm 且在二维像平面严格领先 >= 3.0 px；**25 类**易遮挡接口（含 `QSFP28`、`PinKey`）强制检查定位键与双夹指可见性。

## 3. 云端数据合成与 Qwen3.5-9B 训练（AMLT · 8×A100-40GB）

> **隐私与站点配置约定：** 仓库内 `configs/*.example.yaml` 均已脱敏。首次使用时，请将模板复制到被 `.gitignore` 忽略的 `configs/local/` 下，并替换 `<TARGET_CLUSTER>`、`<WORKSPACE_NAME>`、`<CONTAINER_REGISTRY>`、`<STORAGE_ACCOUNT>`、`<STORAGE_CONTAINER>` 与 `<MANAGED_IDENTITY_RESOURCE_ID>`（同时将 `code.local_dir` 调整为 `$CONFIG_DIR/../../synth` 或 `$CONFIG_DIR/../../train`）。

~~~bash
az login
az account set -s <AZURE_SUBSCRIPTION_ID>

# Part 1: 300k train + 15k dev test -> /mnt/exp/dataset_insert_direction/mixed_79/
micromamba run -n amlt amlt run configs/local/synth_mixed_79_p1.yaml dataset_mixed_79_p1 -y

# Part 2: 三路并行 +300k train + 15k frozen blind test -> mixed_79_p2a/b/c
micromamba run -n amlt amlt run configs/local/synth_mixed_79_p2_parallel.yaml dataset_mixed_79_p2_fast -y

# 等待全部合成完成（p1=1050, p2a=384, p2b=333, p2c=333 分包）后提交 600k 从头训练（LoRA r=64, alpha=128）
micromamba run -n amlt amlt run configs/local/train_qwen35_79.yaml train_insert_direction_mixed_79_r64 -y
~~~

- **两套清单格式分工：** `synth/tools/export_qwen.py --verify-only` 用于对单个分包做只读几何/投影核验（其默认写出的 `qwen.jsonl` 为历史 `dx/dy` 格式）；正式 Qwen3.5-9B **Scheme B1**（`plug / socket / yaw_deg`）训练与评测清单统一由 `train/prepare_qwen_dataset.py` 从 `truth.jsonl` 转换生成。
- **训练安全保护：** `train/train_qwen35.py` 将数据集 SHA-256、学习率、`lora_dropout` 与步数纳入续训签名，防止在已有目录中误续训不兼容实验（可通过 `--resume {auto,never,required}` 显式控制）。

## 4. 本地 Blender 验收与本地 LoRA 评测

~~~bash
# 本地 Blender 几何、夹持与只读分包验证（按需设置 CUDA_VISIBLE_DEVICES=0）
BLEND="${BLENDER_EXE:-.cache/blender/blender-5.3.0-linux-x64/blender}"
CUDA_VISIBLE_DEVICES=0 "$BLEND" -b -t 5 --python-exit-code 1 -P synth/tools/check_connector_meshes.py -- --mounts --plug QSFP28 PinKey --out /tmp/meshes.json
CUDA_VISIBLE_DEVICES=0 "$BLEND" -b -t 5 --python-exit-code 1 -P synth/tools/check_grips.py -- --plug QSFP28 PinKey --out /tmp/grips.json
python3 synth/tools/export_qwen.py <分包目录> --verify-only

# 本地单/双卡评测（先用 prepare_qwen_dataset.py 制作 B1 test_qwen.jsonl，如冻结 Part 2 测试集）
python3 train/eval_local.py \
  --lora-dir local_eval/<your_lora_dir> \
  --test-jsonl /tmp/eval_data/test_qwen.jsonl \
  --image-root /tmp/eval_data \
  --out-dir local_eval/<report_dir>
~~~
