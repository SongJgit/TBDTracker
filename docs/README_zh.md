<h1 align="center">TBDTracker：基于检测跟踪（Tracking-by-Detection）的多目标跟踪器</h1>
<p align="center">
<a href="https://github.com/pre-commit/pre-commit"><img src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit" alt="pre-commit" style="max-width:100%;"></a>
<a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff" style="max-width:100%;"></a>
    <a href=""><img src="https://img.shields.io/badge/python-3.10+-aff.svg"></a>
    <a href=""><img src="https://img.shields.io/badge/os-linux%2C%20win%2C%20mac-pink.svg"></a>
  <a href=""><img alt="powered by Pytorch" src="https://img.shields.io/badge/PyTorch-v1.8+-E97040?logo=pytorch&logoColor=white"></a>
</p>

## 说明

📖 **使用说明（How to Use）**：[中文](how_to_use_zh.md) · [English](how_to_use_en.md)

📄 English README：[README.md](../README.md)

待论文被接收后，我们将上传全部代码。

## 安装

基于学习型卡尔曼滤波的跟踪器（Learning-aided Kalman filtering Trackers）实现自 [FilterNet](https://github.com/SongJgit/filternet)。

## 数据集与路径配置

所有数据集与结果目录的路径都集中在 **`paths/paths.yaml`** 中。当你把项目迁移到另一台机器时，**只需修改这一个文件**，无需改动任何 `configs/data_cfg/*.yaml` 或 `configs/eval_cfg/*.yaml`。

```yaml
# paths/paths.yaml（节选）
COMMON_ROOT:    '/data/MOT_Datasets'                       # 原始数据集公共前缀
DETECTIONS_ROOT: '${PROJECT_ROOT}/results_detected'        # 检测结果公共前缀

# 每个数据集有两类根目录：
ORIGIN_DATAROOT_SNMOT:     '${COMMON_ROOT}/SNMOT'           # 原始（真值）数据集
DET_DATAROOT_SNMOT:        '${DETECTIONS_ROOT}/snmot'       # 检测结果
```

### 两类根目录

| 前缀 | 含义 | 被谁引用 |
| :----- | :------ | :------------ |
| `ORIGIN_DATAROOT_<DS>` | 原始数据集（真值） | `data_cfg` 的 `DATASET_ROOT`、`eval_cfg` 的 `data_root` |
| `DET_DATAROOT_<DS>` | 检测结果根目录 | `data_cfg` 的 `RESULTS_DETECTED`、脚本中的 `SAVE_DIR` / `DETECTED_FOLDER` |

### `ORIGIN_DATAROOT_<DS>` 目录结构（标准 MOT）

每个 `ORIGIN_DATAROOT_<DS>` 指向一个遵循标准 MOT 布局的数据集文件夹。例如
`ORIGIN_DATAROOT_SNMOT` → `${COMMON_ROOT}/SNMOT`：

```
${COMMON_ROOT}/SNMOT/
├── train/                      # 训练划分（依数据集可有可无）
│   ├── seq_0001/
│   │   ├── img1/               # 帧图像（000001.jpg、000002.jpg、……）
│   │   ├── gt/                 # 真值标注
│   │   │   └── gt.txt          # MOT 格式：<frame>,<id>,<x>,<y>,<w>,<h>,<conf>,<class>,<visibility>
│   │   ├── det/                # （可选）官方提供的检测结果
│   │   │   └── det.txt
│   │   └── seqinfo.ini         # 序列元信息（imWidth、imHeight、seqLength、……）
│   └── seq_0002/
│       └── ...
├── val/                        # 验证划分
│   └── ...
├── test/                       # 测试划分（通常不含 gt/）
│   └── ...
└── seqmaps/                    # （可选）划分 -> 序列列表映射
    ├── SNMOT-train.txt
    └── SNMOT-val.txt
```

说明：

- `gt.txt` 使用标准 MOT 格式：`<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,<class>,<visibility>`。
- `eval_cfg` 的 `data_root` 必须与 `ORIGIN_DATAROOT_<DS>` 指向**同一个**文件夹
  （它们共用 `${ORIGIN_DATAROOT_*}` 占位符），从而保证真值与评估始终一致。

### 工作机制

- 配置文件中使用 `${KEY}` 占位符，例如 `DATASET_ROOT: '${ORIGIN_DATAROOT_SNMOT}'`。
  在加载时，`paths/path_resolver.py` 会将其展开为具体路径。

- `DETECTIONS_ROOT` 特意与 `COMMON_ROOT` **分离**：项目盘或数据盘可能会写满，
  因此你可以把检测结果指向另一块硬盘，例如 `DETECTIONS_ROOT: '/data2/results_detected'`。

- 始终可用的特殊占位符：

  - `${PROJECT_ROOT}` → 仓库根目录（可用环境变量 `PROJECT_ROOT` 覆盖）
  - `${COMMON_ROOT}` / `${DETECTIONS_ROOT}` → 见 `paths.yaml`

- 任意键都可以通过同名环境变量在运行时覆盖，例如只把某个数据集的检测结果迁移到另一块盘：

  ```bash
  export DET_DATAROOT_DANCE=/data2/results_detected/dance
  ```

### 典型流程

`detect.py` 将检测结果写入 `DET_DATAROOT_<DS>`，随后 `track.py` 再读回：

```bash
# detect.py  -> 保存到 ${DET_DATAROOT_DANCETRACK}/...
python detect.py --dataset configs/data_cfg/dancetrack-val.yaml

# track.py   -> 从 ${DET_DATAROOT_DANCETRACK}/... 读取
python track.py --dataset_cfg dancetrack-val
```

上面的两条命令都**不传入任何额外的路径参数**：`detect.py` 会回退到
`data_cfg` 中的 `RESULTS_DETECTED` 字段（作为 `--save_dir`），`track.py` 也会回退到
同一个 `RESULTS_DETECTED` 字段（作为 `--detected_folder`），因此检测结果会被自动
写入并从同一位置读回。通常你**无需手动传入**这两个路径参数中的任何一个。

### 特例：检测结果已随数据集提供

某些数据集（例如 SoccerNet）的检测结果已经放在其自身文件夹内。
只需在该数据集的 `data_cfg` 中声明一次即可：

```yaml
# configs/data_cfg/soccernet.yaml
DATASET_ROOT:    '${ORIGIN_DATAROOT_SNMOT}'
RESULTS_DETECTED: '${DET_DATAROOT_SNMOT}'     # 在 paths.yaml 中将 DET_DATAROOT_SNMOT 设为数据集内部的检测路径
```

## 基准测试

<div align="center">

<!-- START TRACKER TABLE -->

| Tracker | Status |Motion Model| HOTA↑ |AssA↑| MOTA↑ | IDF1↑ | IDSW|
| :-----: | :-----: | :---: | :---: | :---: |:---: |:---: |:---:|
| [botsort](https://arxiv.org/abs/2206.14651) | ✅ | | | | |||
| [strongsort](https://arxiv.org/abs/2202.13514) | ✅ | | | || ||
| [bytetrack](https://arxiv.org/abs/2110.06864) | ✅ | KF| 49.95 | 34.80|90.41 |56.22 |1738|
| [bytetrack](https://arxiv.org/abs/2110.06864) | ✅ | KNet| 54.60 | 38.88|92.10 |56.22|1738|
| [bytetrack](https://arxiv.org/abs/2110.06864) | ✅ | SKNet| 50.94 | 35.74|89.99|54.88 |1619|
| [bytetrack](https://arxiv.org/abs/2110.06864) | ✅ | SIKNet| 56.19 |39.97 |92.37 |57.87|1427|
| [ocsort](https://arxiv.org/abs/2203.14360) | ✅ || | | |||
| [imprassoc](https://openaccess.thecvf.com/content/CVPR2023W/E2EAD/papers/Stadler_An_Improved_Association_Pipeline_for_Multi-Person_Tracking_CVPRW_2023_paper.pdf) | ✅ || | | |||
| [deepocsort](https://arxiv.org/abs/2302.11813) | ✅ || | | |||
| [hybridsort](https://arxiv.org/abs/2308.00783) | ❌ || | | |||

<!-- END TRACKER TABLE -->

<sub> 注：评估在 DanceTrack 验证集上进行，使用 Oracle 检测。 </sub>

</div>

<div align="center">

<!-- START TRACKER TABLE -->

| Tracker | Status |Motion Model| HOTA↑ |AssA ↑| MOTA↑ | IDF1↑ | IDSW|
| :-----: | :-----: | :---: | :---: | :---: |:---: |:---: |:---:|
| [botsort](https://arxiv.org/abs/2206.14651) | ✅ | | | | |||
| [strongsort](https://arxiv.org/abs/2202.13514) | ✅ | | | || ||
| [bytetrack](https://arxiv.org/abs/2110.06864) | ✅ | KF| 72.30 | 62.48|94.62|75.58 | 5054|
| [bytetrack](https://arxiv.org/abs/2110.06864) | ✅ | KNet| 75.49 | 66.67|94.71|77.71 | 4354|
| [bytetrack](https://arxiv.org/abs/2110.06864) | ✅ | SKNet| 73.82 | 65.14|94.24|77.43 | 4171|
| [bytetrack](https://arxiv.org/abs/2110.06864) | ✅ | SIKNet| 76.17 | 67.45|95.43|77.81 | 3844|
| [ocsort](https://arxiv.org/abs/2203.14360) | ✅ || | | |||
| [imprassoc](https://openaccess.thecvf.com/content/CVPR2023W/E2EAD/papers/Stadler_An_Improved_Association_Pipeline_for_Multi-Person_Tracking_CVPRW_2023_paper.pdf) | ✅ || | | |||
| [deepocsort](https://arxiv.org/abs/2302.11813) | ✅ || | | |||
| [hybridsort](https://arxiv.org/abs/2308.00783) | ❌ || | | |||

<!-- END TRACKER TABLE -->

<sub> 注：评估在 SoccerNet 测试集上进行，使用 Oracle 检测，即官方提供的检测与嵌入特征。每个跟踪器均使用其官方仓库中给出的原始参数配置。 </sub>

</div>

## 致谢

本仓库的结构与大量代码得益于以下仓库的作者。

- [Yolov7-tracker](https://github.com/JackWoo0831/Yolov7-tracker) ：基于 YOLO 的简单多目标跟踪器。
- [BoxMOT](https://github.com/mikel-brostrom/boxmot) ：用于计算机视觉的多目标跟踪器。
