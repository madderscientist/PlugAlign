# 插接资产与腕部视角验收

> 注：`synth/output/connector_review/` 下的交互图鉴与审阅拼图为本地运行下方重建命令后生成的产物（不进 Git 跟踪）。

当前有 **79 类插头**、**18 种载体**和 **8 种夹爪**。原有 17 类之外，根据参考照片和插合结构增加了 62 类，其中包括 `XT60`、`GX16`、`QSFP28` 和 `PinKey`（单面锯齿弹子锁钥匙）。命令行使用表中精确的类别名，例如 SATA 数据为 `SATA`，电源为 `SATA-Power`，PS/2 为 `Mini-DIN`，四针版为 `S-Video`。端面图从各自接触侧观察，左右两半同尺度、互为镜像，各图独立缩放。

## 用夹爪和插座判断方向

对 20 类插头，夹爪沿插头局部 X 轴闭合，腕相机固定在指定的 Y 侧，允许在该侧左右偏转。这样即使套筒挡住公头内键，也可以通过两根夹指确定插头基准，通过插座的定位槽、地柱或导向件确定目标方向。实机夹取时需要保持相同的键位朝向。沿同一轴反向夹取会引入 180° 歧义。[取景规则与复核代码](src/direction.py)

| 腕相机相对插头的位置 | 类别 |
|---|---|
| −Y 侧 | M8、M12、XLR、DIN5、CEE |
| +Y 侧 | GX16、MIL5015、Mini-DIN、S-Video、ST-Fiber、FC-Fiber、Type-E、NEMA-L21、TOSLINK、SpeakON、EV-J1772、EV-CHAdeMO、EV-Type2、EV-GBT、EV-CCS |

方向专项还覆盖 `BNC`、`SC-Fiber`、`E2000`、`QSFP28` 和 `PinKey`，合计 **25 类**。BNC 的两个卡口相对，允许从 ±Y 两侧取景。SC-Fiber 和 E2000 支持 X、Y 两种夹持，沿 Y 夹取时窄视角从夹指下方观察键脊或防尘盖。

- 12 类同时要求插头和母座的定位件可见，包括 `PinKey`、`QSFP28`、`BNC`、`SC-Fiber`、`E2000`、`SpeakON`、`TOSLINK`、`XLR`、`DIN5`、`CEE`、`EV-J1772` 和 `EV-CHAdeMO`。
- 其余 13 类依靠定向夹持和可见的母座定位件。M8/M12 的固定套有与内键对齐的切平面，GX16/MIL5015 的口沿有压槽。EV-Type2、EV-GBT 和 EV-CCS 的嵌件沿 D 形孔的直边布置。这些都是所建变体的实体结构。

生成器从相机向定位件表面发射射线。至少 3 个且不少于 75% 的采样点须在画面内首命中指定实体，与采样点的距离不超过 0.06 mm。可见点的最大跨度至少 6 px，距这条线的最大垂距至少 2 px。两根夹指的前端投影须在取景框内，每根夹指占 64×40 采样网格的比例至少为 0.6%，夹指之间至少有 4 行能看到插头。未通过的视角重新采样。每帧的 `direction` 记录定位件名称和可见性，CSV 中 `wrist_y_sign` 表示指定取景侧，`plug_feature_required` 表示是否要求公头定位件可见。

## 生成单类腕图

以仓库根目录为工作目录。下面的命令在空的输出目录中生成两个场景，每个场景 3 帧，用 OptiX 渲染、验证投影并画关键点。省略类别列表会遍历全部新增类别。脚本按类别独立启动 Blender，默认的混合验收要求同时出现 standard 和 narrow。

~~~bash
python3 synth/tools/review_connectors.py --out /tmp/connector_check GB2099_CN XT60 PinKey
python3 synth/tools/export_qwen.py /tmp/connector_check/GB2099_CN --verify-only
python3 synth/tools/review_connectors.py --out /tmp/cn_macro --carrier cn_strip --grasp-axis x --plug-style plain --view narrow GB2099_CN
~~~

已有输出使用 `--existing` 重新验标和制图。每个类别的 `images/` 是未画标记的输入；`keypoints.jpg` 是审阅用的拼图。绿色圆圈对应 `tip_px`，红色十字对应 `target_px`。二者是接触平面中两个**轴心**的投影。原始相机参数和毫米位姿保存在 `truth.jsonl`；正式 Qwen3.5-9B Scheme B1 训练清单由 `train/prepare_qwen_dataset.py` 从 `truth.jsonl` 转换生成（`export_qwen.py` 的 `qwen.jsonl` 为早期 `dx/dy` 兼容格式，建议验收时使用 `--verify-only`）。

## 密集多孔场景

`optical_switch` 供 `QSFP28` 和 `SFP` 使用。历史 `SFP` 的 `switch` 筛选仍可用，七字段配方键沿用原名。`QSFP28` 使用 18.35 × 8.50 mm 外壳、52.4 mm 参考长度和内缩 PCB，`lc_attached` 记录预插尾纤状态。[SFF-8661 图 5-1、5-2](https://members.snia.org/document/dl/25959#page=13) · [SFF-8665](https://members.snia.org/document/dl/25963#page=20)

七种多孔载体默认按场景种子抽取约 20% 全空，其余占用 20%–80% 邻孔。`occupied_neighbors` 与 `total_neighbors` 覆盖全部非目标端口，`other_socket_centers_mm` 仅列出同类空孔，且在三维接触面严格领先 >= 1.0 mm、像平面严格领先 >= 3.0 px。夹具、插头及线缆按求值三角面分层计算包围盒，逐姿态检查。

~~~bash
python3 synth/tools/review_connectors.py --dense --carrier optical_switch --out /tmp/dense_review QSFP28 SFP
~~~

## 几何和数据集边界

- [connector_catalog.py](src/connector_catalog.py) 汇集新类别的参考 ID、X 夹持半宽、夹指前端高度、线缆出口、载体、可选 Y 厚度与对称阶数。通过 [models.connector](src/models.py) 分派到电源、数据、工业、音频与钥匙模块。线端实体在 z≥0，设备端实体在 z≤0，插合轴过原点；W、H 是单口占地，单位 mm。
- 国产排插共六组，面板一体开孔。两片插脚的横向中心分别是 ±6.35 mm；孔组原点严格在中间直槽。排插和墙插共享开孔布局：两条斜槽的宽口朝向三条直槽，窄口朝外。对同型邻孔，生成器拒绝更近孔或边界平局（< 1.0 mm / < 3.0 px），导出器用 `other_socket_centers_mm` 分别复算 XY 和像素距离。
- 夹持开口由外壳截面和夹指求值网格确定，只沿闭合轴刚性调整每根夹指。`SD`、`MicroSD` 与 `PinKey` 没有出线段。
- 70 类单向接口的 `symmetry_order=1`，周期为 360°；`BNC`、`USB-C`、`NEMA1`、`Schuko`、`GB2099_CN`、`IEC_C7`、`Lightning`、`Europlug` 和 `Type-L` 共 9 类的 `symmetry_order=2`，周期为 180°。两者均在 ±45° 内采样。
- 全局划分按 `plug, socket, carrier, plug_style, socket_style, gripper, grasp_axis` 七个字段确定，先划分再筛选。历史 2,128 条保留原排序和划分。共 **8,130 条**配方，其中训练集 **7,397 条**、测试集 **732 条**、专用 USB-A 固定实验 1 条，训练与测试重叠 0 条。
- 混合模式续跑会复核目录内已有行的配方、图像编号和方向信息。常驻渲染进程在分包时统一复核。新作业使用新的分包目录或组号，以免复用旧包。

## 尺寸与外观依据

这套网格用于相机合成和插合基准验证。接触界面按照片和图纸参数化，外壳、应力消除套、安装法兰及其颜色是所选变体。下面列出用于校核形状的图纸和产品资料；具体模型值见对应的构造函数。

- 国产两扁脚参考 [GB 1002 尺寸图](https://fong.azurewebsites.net/Travel-adapters/GB1002-2024.pdf#page=9)。IEC 线端参考 [C13 图纸](https://www.quail.com/content/Quail/pdf/DimSpecs/IEC-60320-C13_site.pdf)。Type-E 选用[活动面板形式](https://assets.legrand.com/webf/lt/lt_en_Brochure_Celiane_Internationale.pdf#page=38)，地柱在首次接触平面以下。
- XT60 采用指定的 15.8 × 8.1 mm 外廓，极柱布局参考 [AMASS 图纸](https://s3.amazonaws.com/snapeda/datasheet/XT60-M_AMASS.pdf#page=2)。[Phoenix Contact 三位端子](https://www.phoenixcontact.com/en-il/products/pcb-plug-mstb-25-3-st-508-1757022)采用 5.08 mm 间距。线束参考 [Mini-Fit Jr.](https://www.molex.com/content/dam/molex/molex-dot-com/products/automated/en-us/salesdrawingpdf/555/5557/039012160_sd.pdf) 及 [JST XH](https://www.jst-mfg.com/product/pdf/jpn/XH-H.pdf)。
- 端面与舌板参考 [USB 2.0](https://usb.org/sites/default/files/CabConn20.pdf#page=41)、[SuperSpeed](https://www.usb.org/sites/default/files/CabConn_3_0_Compliance_Document_v1.02_2011-10-04.pdf#page=32)、[Mini-USB](https://www.te.com/en/product-1734205-1.html) 和 [DVI](https://www.mouser.lt/pdfDocs/07_ALTW_DVIconnectors.pdf)。
- 射频与传感器参考 [Radiall 同轴接口图](https://www.radiall.com/media/files/COAX2013_catalog_section18_1.pdf#page=19)、[Amphenol RF](https://www.amphenolrf.com/assets/file/4065789790#page=1)、[Phoenix Contact 圆形传感器接口](https://media.digikey.com/pdf/Data%20Sheets/Phoenix%20Contact%20PDFs/1405995.pdf#page=8)。音频与光纤参考 [NL4FX](https://www.neutrik.com/media/8483/download/Drawing%20NL4FX.pdf?v=9) 和 [FOA 接头图](https://www.foa.org/tech/connID.htm)。

## 重建完整报告

在空目录中运行（需先通过 `synth/amlt/install_blender.sh` 准备本地 Blender 5.3.0，并运行 `python3 synth/assets/fetch_assets.py` 拉齐第三方资产）：

~~~bash
blend="${BLENDER_EXE:-.cache/blender/blender-5.3.0-linux-x64/blender}"
review=/tmp/rebuild_connectors
unset INSERT_JOB_SEED
"$blend" -b -t 5 --python-exit-code 1 -P synth/tools/check_connector_meshes.py -- --mounts --out "$review/meshes.json"
"$blend" -b -t 5 --python-exit-code 1 -P synth/tools/check_grips.py -- --out "$review/grips.json"
"$blend" -b -t 6 --python-exit-code 1 -P synth/tools/connector_catalog_views.py -- --out "$review/pairs" --optix --samples 24
python3 synth/tools/review_connectors.py --out "$review/wrist"
python3 synth/tools/review_connectors.py --out "$review/regression" USB-A USB-C HDMI DP VGA DE9 RJ45 SFP XLR NEMA1 NEMA5 BS1363 AS3112 T12 Schuko CEE
INSERT_JOB_SEED=DIN5 python3 synth/tools/review_connectors.py --out "$review/regression" DIN5
python3 synth/tools/review_connectors.py --out "$review/narrow" --carrier cn_strip --view narrow --grasp-axis x --plug-style plain GB2099_CN
python3 synth/tools/review_connectors.py --out "$review/holdout" --split test --fixed-scene --carrier cn_strip GB2099_CN
python3 synth/tools/review_connectors.py --out "$review/holdout" --split test --view narrow \
  M8 M12 GX16 MIL5015 Mini-DIN S-Video ST-Fiber FC-Fiber Type-E NEMA-L21 TOSLINK SpeakON \
  CEE XLR DIN5 EV-J1772 EV-CHAdeMO EV-Type2 EV-GBT EV-CCS BNC SC-Fiber E2000 QSFP28 PinKey
python3 synth/tools/review_connectors.py --out "$review/hub" --carrier usb_hub USB-A USB-C
python3 synth/tools/review_connectors.py --out "$review/switch" --carrier switch RJ45
python3 synth/tools/summarize_connectors.py --out "$review"
~~~
