# TBDTracker 使用说明

[English version](how_to_use_en.md)

本指南覆盖完整流程：**配置路径 → 准备数据集 → 检测 → 跟踪 → 评估**。

---

## 1. 环境与安装

- Python >= 3.10，支持 Linux / macOS / Windows
- PyTorch >= 1.10

```bash
pip install -e .
```

可选（仅在使用学习型卡尔曼滤波 KNet / SKNet / SIKNet / PKNet 时需要）：

- 安装 [FilterNet](https://github.com/SongJgit/filternet)

### 1.1 权重与预置检测结果（OpenXLab）

检测器权重与 DanceTrack 预置检测结果托管在 OpenXLab 数据集仓库
[`SongJ/TBDTracker`](https://openxlab.org.cn/datasets/SongJ/TBDTracker)：

```
/weights/detector_weights/*.pt                       # 检测器权重
/results_detected/dance/val/<seq>/det/det.txt        # DanceTrack val 检测结果
```

```bash
pip install -U openxlab
openxlab login                 # 输入你 OpenXLab 账号的 AK / SK

cd TBDTracker                  # 仓库根目录

# 1) 检测器权重（约 2.3 GB）
openxlab dataset download --dataset-repo SongJ/TBDTracker --source-path /weights --target-path .
cp -r ./SongJ___TBDTracker/weights/. ./weights/
rm -rf ./SongJ___TBDTracker

# 2) DanceTrack 预置检测结果（约 12 MB）
openxlab dataset download --dataset-repo SongJ/TBDTracker --source-path /results_detected --target-path .
cp -r ./SongJ___TBDTracker/results_detected/. ./results_detected/
rm -rf ./SongJ___TBDTracker
```

说明：

- CLI 固定把内容解到 `<target-path>/SongJ___TBDTracker/` 下，所以需要上面那句 `cp` + `rm` 归位。
- `openxlab dataset info` 无法列出需要登录的仓库的文件（SDK 用的是未登录上下文），请用上面的 `download`
  命令或网页端核对。
- 检测结果就位后，**可跳过 §5.1，直接从 §5.2（跟踪）开始**。
- 也可单独下载某个文件，例如
  `--source-path /weights/detector_weights/yolox_x_dancetrack_ablation.pt`。

### 1.2 数据集（OpenXLab）

本教程用到的两个数据集同样托管在 OpenXLab，以压缩包形式提供：

| 压缩包 | 大小 | 解压后位置 |
| :--- | ---: | :--- |
| `/datasets/DanceTrack.zip` | 18.0 GB | `${COMMON_ROOT}/DanceTrack/{train,val,test}` |
| `/datasets/SNMOT.zip` | 18.5 GB | `${COMMON_ROOT}/SNMOT/{train,test,labels}` |

```bash
cd ${COMMON_ROOT}              # 例如 /data/MOT_Datasets（不存在先创建）

# DanceTrack（约 18 GB）
openxlab dataset download --dataset-repo SongJ/TBDTracker \
    --source-path /datasets/DanceTrack.zip --target-path .
unzip -q ./SongJ___TBDTracker/datasets/DanceTrack.zip -d .
rm -rf ./SongJ___TBDTracker

# SNMOT（约 18.5 GB）
openxlab dataset download --dataset-repo SongJ/TBDTracker \
    --source-path /datasets/SNMOT.zip --target-path .
unzip -q ./SongJ___TBDTracker/datasets/SNMOT.zip -d .
rm -rf ./SongJ___TBDTracker
```

两个压缩包内都已包含顶层目录，所以 `-d .` 会直接得到
[`paths/paths.yaml`](../paths/paths.yaml) 期望的根路径：

```yaml
ORIGIN_DATAROOT_DANCETRACK: '${COMMON_ROOT}/DanceTrack'
ORIGIN_DATAROOT_SNMOT:      '${COMMON_ROOT}/SNMOT'
```

#### MOT → YOLO 格式转换（训练/微调检测器时才需要）

压缩包里是原始 MOT 布局；YOLOX 训练需要 YOLO 布局（`images/`、`labels/` 以及 `<split>.txt` 索引），
由 [`tools/convert_StandardMOT_to_yolo.py`](../tools/convert_StandardMOT_to_yolo.py) 生成：

```bash
# 在仓库根目录执行：索引会写到 ./datasets/<数据集>/<split>.txt
python tools/convert_StandardMOT_to_yolo.py --data_root ${COMMON_ROOT}/DanceTrack --split train --generate_imgs
python tools/convert_StandardMOT_to_yolo.py --data_root ${COMMON_ROOT}/DanceTrack --split val   --generate_imgs

python tools/convert_StandardMOT_to_yolo.py --data_root ${COMMON_ROOT}/SNMOT     --split train --generate_imgs
python tools/convert_StandardMOT_to_yolo.py --data_root ${COMMON_ROOT}/SNMOT     --split test  --generate_imgs
```

每个 split 生成（正是官方 YOLOX 配置期望的布局）：

```
${COMMON_ROOT}/DanceTrack/images/val/dancetrack0004/00000001.jpg   # 指向 val/../img1 的软链接
${COMMON_ROOT}/DanceTrack/labels/val/dancetrack0004/00000001.txt   # "cls xc yc w h"，已归一化
./datasets/DanceTrack/val.txt                                      # 绝对路径索引
```

- `--generate_imgs` 才会创建 `images/` 软链接；只要标签可省略该参数。
- DanceTrack 的 `test` 没有 `gt/gt.txt`（标注未公开），所以转换只覆盖 `train` / `val`；这也是压缩包
  里**不含** `images/`、`labels/` 的原因——软链接解压后会失效，用上面的步骤就地重建即可。
- 只有训练/微调检测器时才需要这一步；用 §1.1 的预训练权重可直接进入 §5.1 检测。

其它说明：

- 打包时用了 `zip -0`（不压缩）：JPEG 帧本身不可压缩，不压缩既不增大体积、解压还更快。
- 另外排除：DanceTrack 的 `images/` 与 `labels/`、第三方 `bytetrack_models/` 与 `centernet_models/`；
  SNMOT 的重复 `*.zip` 归档。SNMOT 的 `labels/` 已保留。
- SNMOT 各序列自带 `det/det.txt`，因此**不需要跑 detect.py**——这也是
  `DET_DATAROOT_SNMOT` 指向数据集自身的原因。
- DanceTrack 与 SoccerNet 各有自己的许可条款，二次分发或商用前请先确认。

---

## 2. 配置路径（最先做这一步）

所有数据集与结果目录路径都集中在 **`paths/paths.yaml`**。把项目迁移到新机器时，**只需修改这一个文件**，无需改动任何 `configs/data_cfg/*.yaml` 或 `configs/eval_cfg/*.yaml`。

```yaml
# paths/paths.yaml（节选）
COMMON_ROOT:    '/data/MOT_Datasets'                    # 原始数据集公共前缀
DETECTIONS_ROOT: '${PROJECT_ROOT}/results_detected'     # 检测结果公共前缀

ORIGIN_DATAROOT_DANCETRACK: '${COMMON_ROOT}/DanceTrack' # 真值数据集
DET_DATAROOT_DANCETRACK:    '${DETECTIONS_ROOT}/dance'  # 检测结果
```

| 前缀 | 含义 | 被谁引用 |
| :----- | :------ | :------------ |
| `ORIGIN_DATAROOT_<DS>` | 原始数据集（真值） | `data_cfg.DATASET_ROOT`、`eval_cfg.data_root` |
| `DET_DATAROOT_<DS>` | 检测结果根目录 | `data_cfg.RESULTS_DETECTED`、脚本中的 `SAVE_DIR` / `DETECTED_FOLDER` |

规则：

- 配置文件中使用 `${KEY}` 占位符，加载时由 `paths/path_resolver.py` 展开为具体路径。
- `${PROJECT_ROOT}` = 仓库根目录（可用环境变量 `PROJECT_ROOT` 覆盖）。
- 任意 key 都可通过同名环境变量临时覆盖：

  ```bash
  export DET_DATAROOT_DANCETRACK=/data2/results_detected/dance
  ```

---

## 3. 准备数据集

每个 `ORIGIN_DATAROOT_<DS>` 需遵循标准 MOT 目录布局：

```
${COMMON_ROOT}/DanceTrack/
├── val/
│   ├── dancetrack0004/
│   │   ├── img1/            # 000001.jpg、000002.jpg、……
│   │   ├── gt/
│   │   │   └── gt.txt       # <frame>,<id>,<x>,<y>,<w>,<h>,<conf>,<class>,<vis>
│   │   ├── det/             # （可选）官方提供的检测结果
│   │   └── seqinfo.ini
│   └── ...
└── seqmaps/                 # （可选）
```

将标准 MOT 数据集转换为训练检测器所用的 YOLO 风格布局：

```bash
python tools/convert_StandardMOT_to_yolo.py --data_root /data/MOT_Datasets/DanceTrack --split val --generate_imgs
```

可选：生成一半的 train/val 划分：

```bash
python tools/half_dataset.py --source /data/MOT_Datasets/DanceTrack/train copy
# 结果 -> /data/MOT_Datasets/DanceTrack-tr50-val50
```

---

## 4. 流程总览

检测与跟踪解耦：检测器只跑**一次**，所有跟踪器复用同一份检测结果（推荐做法）：

```
detect.py  ──►  results_detected/<ds>/<split>/<seq>/det/det.txt
                       │
track.py   ◄───────────┘   ──►  results_tracked/<dataset>/<tracker>/<save_folder>/<split>/
                                       │
eval       ◄──────────────────────────┘   ──►  .../<split>/trackeval/
```

三种等价的工作流：

1. 端到端：检测 → 跟踪 → 评估
2. 两阶段：（检测 + 跟踪）→ 评估
3. **模块化（推荐）**：预计算检测 → （跟踪 + 评估）

---

## 5. 分步操作（以 DanceTrack 为例）

### 5.1 检测

```bash
sh ./scripts/dancetrack/dance_detect.sh
```

或直接调用 `detect.py` —— 它读取 `configs/data_cfg/<name>.yaml`，输出目录未指定时自动回退到 `RESULTS_DETECTED`：

```bash
python detect.py \
    --dataset dancetrack-val \
    --detector yolox \
    --weights ./weights/detector_weights/yolox_x_dancetrack_ablation.pt \
    --yolox_exp_file ./tracker/detectors/yolox_utils/yolox_x_ablation.py \
    --conf_thresh 0.1 --nms_thresh 0.7 \
    --device 0
```

主要参数：

| 参数 | 默认值 | 说明 |
| :------- | :------ | :---------- |
| `--dataset` | *（必填）* | `configs/data_cfg/` 下的配置名，如 `dancetrack-val` |
| `--detector` | `yolo` | 检测器类型（`yolo`、`yolox` 等） |
| `--weights` | `./weights/best.pt` | 检测器权重 |
| `--save_dir` | 取自 `RESULTS_DETECTED` | 检测结果输出目录 |
| `--conf_thresh` / `--nms_thresh` | `0.1` / `0.7` | 置信度与 NMS 阈值 |
| `--device` | `0` | CUDA 设备号，或 `cpu` |
| `--save_images` / `--save_videos` | 关闭 | 保存可视化结果 |

检测结果写入 `${DET_DATAROOT_DANCETRACK}/val/<seq>/det/det.txt`。

### 5.2 跟踪 + 评估

```bash
sh ./scripts/dancetrack/track_from_fold_byte_knet.sh
```

或直接调用 `track.py`：

```bash
python track.py \
    --dataset dancetrack-val \
    --tracker bytetrack \
    --cfg_options tracker.motion_format=knet \
    --motion_model_path /path/to/knet.ckpt \
    --eval_yaml DanceTrack \
    --save_folder fromdet-KF \
    file --detected_folder ./results_detected/dance/val
```

主要参数：

| 参数 | 说明 |
| :------- | :---------- |
| `--dataset` | `configs/data_cfg/` 下的配置名 |
| `--tracker` | `configs/tracker_cfg/` 下的跟踪器：`sort`、`bytetrack`、`botsort`、`ocsort`、`sparsetrack`、`hybridsort`、`improassoc`、`tracktrack` |
| `--cfg_options` | 覆盖跟踪器配置中的任意字段，如 `tracker.motion_format=knet` |
| `--motion_model_path` | 学习型滤波器权重（FilterNet `.ckpt`） |
| `--motion_model_type` | `knet`（逐条前向）或 `knet_batched`（批量前向，约快 2–3 倍） |
| `--motion_model_device` | `cpu`（默认）或 `cuda` |
| `--eval_yaml` | `configs/eval_cfg/` 下的配置名；指定后跟踪结束自动评估 |
| `--save_folder` | `results_tracked/<dataset>/<tracker>/` 下的子目录名 |
| `--min_area` | 过滤面积小于此值的框（默认 150） |
| `--save_images` / `--save_videos` | 保存可视化结果 |
| `file` / `detector` | 子命令：`file --detected_folder ...` 读取预计算检测；`detector` 在线运行检测器 |

输出结构：

```
results_tracked/dancetrack-val/bytetrack/fromdet-KF/val/
├── <seq>.txt                    # MOT 格式跟踪结果
├── configs/                     # dataset_cfg / tracker_cfg / eval 配置快照
└── trackeval/                   # 评估结果（指定 --eval_yaml 时生成）
```

### 5.3 仅评估

对已有跟踪结果重新评估：编辑 `configs/eval_cfg/<name>.yaml` 中的 `trackers_folder`，然后：

```bash
sh ./scripts/eval.sh          # 使用 configs/eval_cfg/DanceTrack.yaml
# 或
python run_custom_dataset_eval.py --config_path configs/eval_cfg/DanceTrack.yaml
```

结果写入 `<trackers_folder>/trackeval/` 并以表格打印：

```
+---------+--------+--------+--------+--------+--------+--------+
|  Class  |   HOTA |   DetA |   AssA |   MOTA |   IDF1 |   IDSW |
+=========+========+========+========+========+========+========+
|  valid  | 53.072 | 76.447 | 36.998 | 91.964 | 56.685 |   1693 |
+---------+--------+--------+--------+--------+--------+--------+
```

---

## 6. 运动模型

用 `--cfg_options tracker.motion_format=<name>` 切换任意跟踪器的运动模型：

| 类别 | 可选值 |
| :------- | :----- |
| 经典卡尔曼 | `sort`、`byte`、`botsort`、`ocsort`、`strongsort`、`sparse`、`ucmc`、`tracktrack`、`hybridsort`、`improassoc` |
| 学习型（KNet 系列） | `knet`、`knet_batched` |

KNet 示例：

```bash
python track.py --dataset dancetrack-val --tracker bytetrack \
    --cfg_options tracker.motion_format=knet \
    --motion_model_path /path/to/KNet.ckpt \
    --motion_model_type knet_batched \
    --eval_yaml DanceTrack --save_folder fromdet-KNet \
    file --detected_folder ./results_detected/dance/val
```

说明：

- `knet` 每个轨迹单独前向一次；`knet_batched` 将同一阶段的所有轨迹批量前向（约快 2–3 倍，指标完全一致）。详见 [batched_motion_model_acceleration.md](batched_motion_model_acceleration.md)。
- 使用 `--motion_model_path` 需要先安装 FilterNet。

---

## 7. 现成脚本

脚本按数据集分组放在 `scripts/` 下：

```
scripts/
├── dancetrack/      # 检测 + 跟踪（KF / KNet / YOLO11 …）
├── antiuav/  mmuav/  bisai/  snmot/  track_drone/  track_drone_semi/  mmuav-ablation/
├── eval.sh          # 仅评估
├── mot17_detect.sh  mot20_detect.sh
└── track_from_fold_mot17.sh  track_from_fold_mot20.sh  ...
```

命名约定：`track_from_fold_<tracker>[_<motion>].sh`，例如：

- `track_from_fold_byte.sh` — ByteTrack + 原始卡尔曼滤波
- `track_from_fold_byte_knet.sh` — ByteTrack + KNet
- `track_from_fold_byte_knet_batched_fullval.sh` — ByteTrack + 批量 KNet（全验证集 FPS 基准）

运行前先修改脚本顶部的变量（`DATASET_CFG`、`TRACKER_CFG`、`EVAL_YAML`、`DETECTED_FOLDER`、`MOTION_MODEL_PATHS`）。多数脚本会遍历多个权重，每次运行写入各自的 `SAVE_FOLDER`。

---

## 8. 可用配置一览

- **数据集** — `configs/data_cfg/`：`dancetrack-val`、`dancetrack-train`、`soccernet-test`、`mot17-half-val`、`mot17-half-train`、`mot20-half-val`、`mot20-half-train`、`AntiUAV-val`、`AntiUAV-train`、`MMUAV-test`、`MMUAV-train`、`MMUAV-ablation`、`TrackDrone-test`、`TrackDrone-train`、`Semi-val`、`bisai` ……
- **跟踪器** — `configs/tracker_cfg/`：`sort`、`bytetrack`、`botsort`、`ocsort`、`sparsetrack`、`hybridsort`、`improassoc`、`tracktrack`
- **评估** — `configs/eval_cfg/`：`DanceTrack`、`SNMOT`、`MOT17_half-val`、`MOT20_half-val`、`AntiUAV`、`MMUAV-*`、`TrackDrone-*`、`Semi-val` …

---

## 9. 常见问题

**Q：数据集路径 `FileNotFoundError`。**
修改 `paths/paths.yaml` —— 换机器时只需要改这一个文件。

**Q：检测文件找不到或为空。**
检查 `paths.yaml` 中 `DET_DATAROOT_<DS>` 是否指向 `detect.py` 的输出位置，或用 `--detected_folder` 显式指定。检测缺失会退化为空帧处理（不会报错），但指标会失真。

**Q：使用 `--motion_model_path` 时报 `filternet` 导入错误。**
安装 [FilterNet](https://github.com/SongJgit/filternet)；或去掉 `--motion_model_path`，回退到经典卡尔曼滤波。

**Q：如何接入新数据集？**
1. 按标准 MOT 布局放到 `${COMMON_ROOT}/<name>`。
2. 在 `paths/paths.yaml` 中添加 `ORIGIN_DATAROOT_<NAME>` / `DET_DATAROOT_<NAME>`。
3. 新建 `configs/data_cfg/<name>.yaml` 与 `configs/eval_cfg/<Name>.yaml`（复制现有的一对并修改）。
4. 用新名字依次运行 `detect.py` → `track.py`。
