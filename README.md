<h1 align="center">TBDTracker: Tracking-by-Detection Trackers for Multiple Object Tracking</h1>
<p align="center">
<a href="https://github.com/pre-commit/pre-commit"><img src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit" alt="pre-commit" style="max-width:100%;"></a>
<a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff" style="max-width:100%;"></a>
    <a href=""><img src="https://img.shields.io/badge/python-3.10+-aff.svg"></a>
    <a href=""><img src="https://img.shields.io/badge/os-linux%2C%20win%2C%20mac-pink.svg"></a>
  <a href=""><img alt="powered by Pytorch" src="https://img.shields.io/badge/PyTorch-v1.8+-E97040?logo=pytorch&logoColor=white"></a>
</p>

## Notice
🎉🎉🎉Excited to share that our paper "LAKALMANTRACKER: ROBUST LEARNING-AIDED KALMAN FILTERING FOR MULTI-OBJECT TRACKING" has been accepted to ICASSP 2026! 🎉🎉🎉
We will upload all the code once the paper has been accepted.

🎉🎉🎉Excited to share that our paper "Motion Estimation for Multi-Object Tracking using KalmanNet with Semantic-Independent Encoding" has been accepted to Information Fusion! 🎉🎉🎉

We are currently organizing the code and uploading it in stages.

📖 中文文档：[docs/README_zh.md](docs/README_zh.md)

📖 **How to Use**：[English](docs/how_to_use_en.md) · [中文](docs/how_to_use_zh.md)

📦 **Weights, datasets & precomputed detections**：[OpenXLab `SongJ/TBDTracker`](https://openxlab.org.cn/datasets/SongJ/TBDTracker)
— see the [Quick Start](docs/how_to_use_en.md#quick-start-zero--tracking-result) / [快速开始](docs/how_to_use_zh.md#快速开始从零到一条跟踪结果) for the full command sequence.

## 📄 Documentation


<details open>
<summary>Install</summary>

If you want to use Learning-aided Kalman filtering (LAKF), you need to install FilterNet [FilterNet](https://github.com/SongJgit/filternet). 

Otherwise, you only need to install the required dependencies:

```bash
pip install -e .
```

</details>

## Dataset & Path Configuration

All dataset and result-directory paths are centralized in **`paths/paths.yaml`**.
When you move the project to a new machine, **edit only this one file** — you do
not need to touch any `configs/data_cfg/*.yaml` or `configs/eval_cfg/*.yaml`.

```yaml
# paths/paths.yaml (excerpt)
COMMON_ROOT:    '/data/MOT_Datasets'                       # original datasets prefix
DETECTIONS_ROOT: '${PROJECT_ROOT}/results_detected'        # detection results prefix

# Two kinds of roots per dataset:
ORIGIN_DATAROOT_SNMOT:     '${COMMON_ROOT}/SNMOT'           # ground-truth dataset
DET_DATAROOT_SNMOT:        '${DETECTIONS_ROOT}/snmot'       # detection results
```

### Two root types

| Prefix | Meaning | Referenced by |
| :----- | :------ | :------------ |
| `ORIGIN_DATAROOT_<DS>` | Original dataset (ground truth) | `data_cfg` `DATASET_ROOT`, `eval_cfg` `data_root` |
| `DET_DATAROOT_<DS>` | Detection results root | `data_cfg` `RESULTS_DETECTED`, scripts `SAVE_DIR` / `DETECTED_FOLDER` |

### How it works

- Config files use `${KEY}` placeholders, e.g. `DATASET_ROOT: '${ORIGIN_DATAROOT_SNMOT}'`.
  At load time `paths/path_resolver.py` expands them to concrete paths.

- `DETECTIONS_ROOT` is kept **separate** from `COMMON_ROOT` on purpose: the project /
  data disk may fill up, so you can point detections at another disk, e.g.
  `DETECTIONS_ROOT: '/data2/results_detected'`.

- Special placeholders always available:

  - `${PROJECT_ROOT}` → repository root (override via env `PROJECT_ROOT`)
  - `${COMMON_ROOT}` / `${DETECTIONS_ROOT}` → see `paths.yaml`

- Any key can be overridden per-run with an environment variable of the same name, e.g.
  to move just one dataset's detections to another disk:

  ```bash
  export DET_DATAROOT_DANCE=/data2/results_detected/dance
  ```

### Typical pipeline

`detect.py` writes detections to `DET_DATAROOT_<DS>`, then `track.py` reads them back:

```bash
# detect.py  -> saves to ${DET_DATAROOT_DANCETRACK}/...
python detect.py --dataset dancetrack-val

# track.py   -> reads from ${DET_DATAROOT_DANCETRACK}/...
python track.py --dataset dancetrack-val
```

Both commands above run with **no extra path arguments**: `detect.py` falls back to
the `RESULTS_DETECTED` key (for its `--save_dir`) and `track.py` falls back to the
same key (for its `--detected_folder`), so detections are written and read from the
same location automatically.

### Exception: detections shipped inside the dataset

Some datasets (e.g. SoccerNet) already provide detections inside their own folder.
Declare that once in the dataset's `data_cfg`:

```yaml
# configs/data_cfg/soccernet-test.yaml
DATASET_ROOT:    '${ORIGIN_DATAROOT_SNMOT}'
RESULTS_DETECTED: '${DET_DATAROOT_SNMOT}'     # set DET_DATAROOT_SNMOT in paths.yaml to the in-dataset path
```

<details open>
<summary>Usage</summary>
For convenience, we decouple detection from tracking. This allows the detector to run only once, enabling multiple trackers to reuse the same detection results.
This approach reduces detector inference time while ensuring consistent inputs, which benefits researchers focusing solely on tracker performance.
Of course, detection, tracking, and evaluation can also be performed in a single pipeline. Consequently, the workflow can be organized into the following configurations:

1. End-to-end: Detection → Tracking → Evaluation
2. Two-stage: (Detection + Tracking) → Evaluation
3. Modular: Detection (precomputed) → (Tracking + Evaluation)
We consider the third configuration to be best practice: detections are precomputed and saved to a specified path, then used jointly by tracking and evaluation. This avoids the overhead of repeated detection inference while maintaining flexibility across different trackers.


### Preprocess

#### Convert the dataset format to the required format
We default to using the YOLO format, so we need to convert the standard MOT format to YOLO format.

Convert the train dataset to YOLO format:
```bash
 python tools/convert_StandardMOT_to_yolo.py --data_root /data/MOT_Datasets/DanceTrack --split train --generate_imgs
```

Convert the val dataset to YOLO format:
```bash
 python tools/convert_StandardMOT_to_yolo.py --data_root /data/MOT_Datasets/DanceTrack --split val --generate_imgs
```

If half the train dataset:
```bash
python tools/half_dataset.py --source /data/MOT_Datasets/DanceTrack/train copy
```
The half-dataset is stored in `/data/MOT_Datasets/DanceTrack-tr50-val50`. 
Then perform the preceding format conversion, but note that `--data_root` needs to be modified to `/data/MOT_Datasets/DanceTrack-tr50-val50`.


### ✨ Best Practices: Detection, Tracking + Evaluation
#### 1. Detect
Modify the `DATASET_ROOT` parameter in `./configs/data_cfg/dancetrack-val.yaml` to your local directory path.

Then run
```bash
sh ./scripts/dance_detect.sh
```
Detection results are stored in `./results_detected/dance/val`.

#### 2. Track + Evaluation
Modify the `data_root` parameter in `./configs/eval_cfg/DanceTrack.yaml` to your local directory path (same to `DATASET_ROOT` in `./configs/data_cfg/dancetrack-val.yaml`).

Modify the `DETECTED_FOLDER` parameter in `./scripts/track_from_fold_dance_sort_kf.sh` to detection results path `./results_detected/dance/val`.

Modify the tracker parameter in `./configs/tracker_cfg/sort.py` to the tracker you want to use.

Then run
```bash
sh ./scripts/track_from_fold_dance_sort.sh
```

You will receive the following outputs

```bash
CustomDataset ./results_tracked/dancetrack-val/sort/fromdet-KF/val
TrackEval COMBINED Metrics (All Sequences Merged):CustomDataset-./results_tracked/dancetrack-val/sort/fromdet-KF/val
+---------+--------+--------+--------+--------+--------+--------+
|  Class  |   HOTA |   DetA |   AssA |   MOTA |   IDF1 |   IDSW |
+=========+========+========+========+========+========+========+
|  valid  | 53.072 | 76.447 | 36.998 | 91.964 | 56.685 |   1693 |
+---------+--------+--------+--------+--------+--------+--------+
Eval results saved to: ./results_tracked/dancetrack-val/sort/fromdet-KF/val/trackeval
Evaluation done
Tracked results saved to ./results_tracked/dancetrack-val/sort/fromdet-KF/val
Eval track from ./results_tracked/dancetrack-val/sort/fromdet-KF/val
```

Tracking results and evaluation results are stored in `./results_tracked/dancetrack-val/sort/fromdet_KF`.



### Only Evaluation
Modify the parameters in `./configs/eval_cfg/DanceTrack.yaml`:
```
data_root: Same as `DATASET_ROOT` in `./configs/data_cfg/dancetrack-val.yaml`
trackers_folder: The tracked results folder like  `./results_tracked/dancetrack-val/sort/fromdet_KF`
```

Then run 
```bash
sh ./scripts/eval.sh
```
The evaluation results are stored in  the tracked results folder  `./results_tracked/dancetrack-val/sort/fromdet_KF/trackeval`

</details>

## Benchmark

**Notes**:The learning-aided Kalman filter (LAKF), such as KalmanNet(KNet), Split-KalmanNet(SKNet), and Semantic-Independent-KalmanNet(SIKNet), were trained on a semi-synthetic dataset, then integrated into the Tracker as an replacement to KF. Therefore, the noise parameters in the semi-synthetic dataset affect performance. Consequently, different versions of HOTA exist, as they originate from two distinct papers.


### DanceTrack
NOTES: The evaluation was conducted on the DanceTrack validation set. Oracle detections.
The semi-synthetic dataset used to train LAKF was constructed from the first half of the trajectories in the DanceTrack training set.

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
</div>
</details>


<div align="center">
<table style="border-collapse: collapse; border: none; border-spacing: 0; text-align: center;">
  <!-- 表头行（加粗 + 自然行高） -->
  <tr>
    <td style="padding: 3pt 3pt;"><b>Tracker</b></td>
    <td style="padding: 3pt 3pt;"><b>Motion Model</b></td>
    <td style="padding: 3pt 3pt;"><b>Status</b></td>
    <td style="padding: 3pt 3pt;"><b>HOTA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>DetA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>AssA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>MOTA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>IDF1</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>IDSw↓</b></td>
  </tr>

  <!-- SORT 组 -->
  <tr>
    <td rowspan="5" style="padding: 3pt 3pt;"><a href="http://ieeexplore.ieee.org/document/7533003/" target="_blank">SORT</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td>
    <td style="padding: 3pt 3pt;">53.07</td>
    <td style="padding: 3pt 3pt;">76.45</td>
    <td style="padding: 3pt 3pt;">37.00</td>
    <td style="padding: 3pt 3pt;">91.96</td>
    <td style="padding: 3pt 3pt;">56.69</td>
    <td style="padding: 3pt 3pt;">1693</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">KNet</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td>
    <td style="padding: 3pt 3pt;">55.92</td>
    <td style="padding: 3pt 3pt;">79.29</td>
    <td style="padding: 3pt 3pt;">39.61</td>
    <td style="padding: 3pt 3pt;">91.90</td>
    <td style="padding: 3pt 3pt;">57.19</td>
    <td style="padding: 3pt 3pt;">1677</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">SKNet</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td>
    <td style="padding: 3pt 3pt;">55.38</td>
    <td style="padding: 3pt 3pt;">79.27</td>
    <td style="padding: 3pt 3pt;">38.87</td>
    <td style="padding: 3pt 3pt;">91.91</td>
    <td style="padding: 3pt 3pt;">55.84</td>
    <td style="padding: 3pt 3pt;">1670</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">SIKNet</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td>
    <td style="padding: 3pt 3pt;">57.88</td>
    <td style="padding: 3pt 3pt;">81.00</td>
    <td style="padding: 3pt 3pt;">41.52</td>
    <td style="padding: 3pt 3pt;">92.00</td>
    <td style="padding: 3pt 3pt;">57.35</td>
    <td style="padding: 3pt 3pt;">1680</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">PKNet</td>
    <td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td>
  </tr>

  <!-- ByteTrack 组 -->
  <tr>
    <td rowspan="5" style="padding: 3pt 3pt;"><a href="https://link.springer.com/10.1007/978-3-031-20047-2_1" target="_blank">ByteTrack</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td>
    <td style="padding: 3pt 3pt;">49.95</td>
    <td style="padding: 3pt 3pt;">71.95</td>
    <td style="padding: 3pt 3pt;">34.80</td>
    <td style="padding: 3pt 3pt;">90.41</td>
    <td style="padding: 3pt 3pt;">56.22</td>
    <td style="padding: 3pt 3pt;">1738</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">KNet</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td>
    <td style="padding: 3pt 3pt;">56.04</td>
    <td style="padding: 3pt 3pt;">78.56</td>
    <td style="padding: 3pt 3pt;">40.14</td>
    <td style="padding: 3pt 3pt;">92.27</td>
    <td style="padding: 3pt 3pt;">59.76</td>
    <td style="padding: 3pt 3pt;">1424</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">SKNet</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td>
    <td style="padding: 3pt 3pt;">56.15</td>
    <td style="padding: 3pt 3pt;">78.29</td>
    <td style="padding: 3pt 3pt;">40.45</td>
    <td style="padding: 3pt 3pt;">92.06</td>
    <td style="padding: 3pt 3pt;">58.69</td>
    <td style="padding: 3pt 3pt;">1485</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">SIKNet</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td>
    <td style="padding: 3pt 3pt;">58.42</td>
    <td style="padding: 3pt 3pt;">79.62</td>
    <td style="padding: 3pt 3pt;">43.03</td>
    <td style="padding: 3pt 3pt;">92.24</td>
    <td style="padding: 3pt 3pt;">59.67</td>
    <td style="padding: 3pt 3pt;">1452</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">PKNet</td>
    <td style="padding: 3pt 3pt;"><span style="color:#1f2328">✅</span></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td>
  </tr>
    <!-- OC-SORT 行 -->
  <tr>
    <td style="padding: 3pt 3pt;"><a href="https://arxiv.org/abs/2203.14360" target="_blank">OC-SORT</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">52.04</td>
    <td style="padding: 3pt 3pt;">80.55</td>
    <td style="padding: 3pt 3pt;">33.76</td>
    <td style="padding: 3pt 3pt;">91.70</td>
    <td style="padding: 3pt 3pt;">51.53</td>
    <td style="padding: 3pt 3pt;">2308</td>
  </tr>
</table>
</div>



### SoccerNet
NOTES: The evaluation was conducted on the SoccerNet testing set. Oracle detections. The semi-synthetic dataset used to train LAKF was constructed from the first half of the trajectories in the SoccerNet training set.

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



</div>
</details>
<div align="center">
<table style="border-collapse: collapse; border: none; border-spacing: 0; text-align: center;">
  <tr>
    <td style="padding: 3pt 3pt;"><b>Tracker</b></td>
    <td style="padding: 3pt 3pt;"><b>Motion Model</b></td>
    <td style="padding: 3pt 3pt;"><b>Status</b></td>
    <td style="padding: 3pt 3pt;"><b>HOTA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>DetA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>AssA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>MOTA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>IDF1</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>IDSw↓</b></td>
  </tr>

  <!-- SORT 组 -->
  <tr>
    <td rowspan="5" style="padding: 3pt 3pt;"><a href="https://ieeexplore.ieee.org/document/7533003" target="_blank">SORT</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">71.65</td>
    <td style="padding: 3pt 3pt;">86.78</td>
    <td style="padding: 3pt 3pt;">59.26</td>
    <td style="padding: 3pt 3pt;">93.40</td>
    <td style="padding: 3pt 3pt;">70.91</td>
    <td style="padding: 3pt 3pt;">9294</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">KNet</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">76.83</td>
    <td style="padding: 3pt 3pt;">88.41</td>
    <td style="padding: 3pt 3pt;">66.85</td>
    <td style="padding: 3pt 3pt;">94.15</td>
    <td style="padding: 3pt 3pt;">76.02</td>
    <td style="padding: 3pt 3pt;">7418</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">SKNet</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">74.78</td>
    <td style="padding: 3pt 3pt;">90.07</td>
    <td style="padding: 3pt 3pt;">62.14</td>
    <td style="padding: 3pt 3pt;">94.28</td>
    <td style="padding: 3pt 3pt;">72.12</td>
    <td style="padding: 3pt 3pt;">7147</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">SIKNet</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">79.02</td>
    <td style="padding: 3pt 3pt;">91.07</td>
    <td style="padding: 3pt 3pt;">68.61</td>
    <td style="padding: 3pt 3pt;">94.61</td>
    <td style="padding: 3pt 3pt;">76.70</td>
    <td style="padding: 3pt 3pt;">6270</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">PKNet</td>
    <td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td>
  </tr>

  <!-- ByteTrack 组 -->
  <tr>
    <td rowspan="5" style="padding: 3pt 3pt;"><a href="https://link.springer.com/10.1007/978-3-031-20047-2_1" target="_blank">ByteTrack</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">72.30</td>
    <td style="padding: 3pt 3pt;">83.44</td>
    <td style="padding: 3pt 3pt;">62.48</td>
    <td style="padding: 3pt 3pt;">94.62</td>
    <td style="padding: 3pt 3pt;">75.58</td>
    <td style="padding: 3pt 3pt;">5054</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">KNet</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">78.39</td>
    <td style="padding: 3pt 3pt;">88.49</td>
    <td style="padding: 3pt 3pt;">69.54</td>
    <td style="padding: 3pt 3pt;">95.16</td>
    <td style="padding: 3pt 3pt;">78.54</td>
    <td style="padding: 3pt 3pt;">3902</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">SKNet</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">77.90</td>
    <td style="padding: 3pt 3pt;">90.57</td>
    <td style="padding: 3pt 3pt;">67.05</td>
    <td style="padding: 3pt 3pt;">95.92</td>
    <td style="padding: 3pt 3pt;">76.52</td>
    <td style="padding: 3pt 3pt;">3633</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">SIKNet</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">80.83</td>
    <td style="padding: 3pt 3pt;">91.51</td>
    <td style="padding: 3pt 3pt;">71.44</td>
    <td style="padding: 3pt 3pt;">95.82</td>
    <td style="padding: 3pt 3pt;">79.05</td>
    <td style="padding: 3pt 3pt;">3378</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;">PKNet</td>
    <td style="padding: 3pt 3pt;">✅</td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td><td style="padding: 3pt 3pt;"></td>
  </tr>

  <!-- OC-SORT 行 -->
  <tr>
    <td style="padding: 3pt 3pt;"><a href="https://arxiv.org/abs/2203.14360" target="_blank">OC-SORT</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">70.07</td>
    <td style="padding: 3pt 3pt;">93.10</td>
    <td style="padding: 3pt 3pt;">52.73</td>
    <td style="padding: 3pt 3pt;">90.67</td>
    <td style="padding: 3pt 3pt;">62.94</td>
    <td style="padding: 3pt 3pt;">15405</td>
  </tr>
</table>
</div>


### MIATrack
Maneuver Infrared Anti-UAV Tracking Dataset (MIATrack)
Detections from YOLO26m.
Datasets from [(OpenDataLab)](https://openxlab.org.cn/datasets/SongJ/MIATrack/tree/main).
</div>
</details>
<div align="center">
<table style="border-collapse: collapse; border: none; border-spacing: 0; text-align: center;">
  <tr>
    <td style="padding: 3pt 3pt;"><b>Tracker</b></td>
    <td style="padding: 3pt 3pt;"><b>Motion Model</b></td>
    <td style="padding: 3pt 3pt;"><b>Status</b></td>
    <td style="padding: 3pt 3pt;"><b>HOTA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>DetA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>AssA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>MOTA</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>IDF1</b><span style="color:#1f2328">↑</span></td>
    <td style="padding: 3pt 3pt;"><b>IDSw↓</b></td>
  </tr>

  <!-- SORT 组 -->
  <tr>
    <td style="padding: 3pt 3pt;"><a href="https://ieeexplore.ieee.org/document/7533003" target="_blank">SORT</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">33.546</td>
    <td style="padding: 3pt 3pt;">35.849</td>
    <td style="padding: 3pt 3pt;">32.223</td>
    <td style="padding: 3pt 3pt;">46.501</td>
    <td style="padding: 3pt 3pt;">39.788</td>
    <td style="padding: 3pt 3pt;">754</td>
  </tr>

  <!-- ByteTrack 组 -->
  <tr>
    <td style="padding: 3pt 3pt;"><a href="https://link.springer.com/10.1007/978-3-031-20047-2_1" target="_blank">ByteTrack</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">40.921</td>
    <td style="padding: 3pt 3pt;">43.220</td>
    <td style="padding: 3pt 3pt;">39.688</td>
    <td style="padding: 3pt 3pt;">58.557</td>
    <td style="padding: 3pt 3pt;">49.901</td>
    <td style="padding: 3pt 3pt;">210</td>
  </tr>

  <!-- OC-SORT 行 -->
  <tr>
    <td style="padding: 3pt 3pt;"><a href="https://arxiv.org/abs/2203.14360" target="_blank">OC-SORT</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">22.573</td>
    <td style="padding: 3pt 3pt;">32.157</td>
    <td style="padding: 3pt 3pt;">18.042</td>
    <td style="padding: 3pt 3pt;">35.318</td>
    <td style="padding: 3pt 3pt;">23.666</td>
    <td style="padding: 3pt 3pt;">2390</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;"><a href="https://arxiv.org/abs/2203.14360" target="_blank">SparseTrack</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
    <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">31.912</td>
    <td style="padding: 3pt 3pt;">38.559</td>
    <td style="padding: 3pt 3pt;">26.684</td>
    <td style="padding: 3pt 3pt;">46.455</td>
    <td style="padding: 3pt 3pt;">37.236</td>
    <td style="padding: 3pt 3pt;">2055</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;"><a href="https://arxiv.org/abs/2203.14360" target="_blank">ImprAsso</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
        <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">44.535</td>
    <td style="padding: 3pt 3pt;">55.747</td>
    <td style="padding: 3pt 3pt;">36.439</td>
    <td style="padding: 3pt 3pt;">68.856</td>
    <td style="padding: 3pt 3pt;">50.732</td>
    <td style="padding: 3pt 3pt;">2659</td>
  </tr>
  <tr>
    <td style="padding: 3pt 3pt;"><a href="https://arxiv.org/abs/2203.14360" target="_blank">HybridSORT</a></td>
    <td style="padding: 3pt 3pt;">Kalman filter (Original)</td>
        <td style="padding: 3pt 3pt;">✅</td>
    <td style="padding: 3pt 3pt;">42.040</td>
    <td style="padding: 3pt 3pt;">48.493</td>
    <td style="padding: 3pt 3pt;">38.810</td>
    <td style="padding: 3pt 3pt;">65.929</td>
    <td style="padding: 3pt 3pt;">49.629</td>
    <td style="padding: 3pt 3pt;">282</td>
  </tr>


</table>
</div>



## Citation

If you find this repo useful, please cite our papers.
<a id="anchor1"></a>

```bibtex

@INPROCEEDINGS{11463682,
  author={Song, Jian and Mei, Wei and Xu, Yunfeng and Fu, Qiang and Kou, Renke and Bu, Lina and Long, Yucheng},
  booktitle={ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)}, 
  title={LAKALMANTracker: Robust Learning-Aided Kalman Filtering for Multi-Object Tracking}, 
  year={2026},
  volume={},
  number={},
  pages={3821-3825},
  keywords={Feeds;Antennas;Kalman filters;Filters;Videos;Protocols;Video equipment;HTTP;Bot (Internet);Over-the-top media services;Model-based deep learning;Multi-object tracking;Kalman filter;KalmanNet;Motion Estimation},
  doi={10.1109/ICASSP55912.2026.11463682}}

@misc{song2025motionestimationmultiobjecttracking,
      title={Motion Estimation for Multi-Object Tracking using KalmanNet with Semantic-Independent Encoding},
      author={Jian Song and Wei Mei and Yunfeng Xu and Qiang Fu and Renke Kou and Lina Bu and Yucheng Long},
      year={2025},
      eprint={2509.11323},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2509.11323},
}
```
## Acknowledgement

The structure of this repository and much of the code is thanks to the authors of the following repositories.

- [Yolov7-tracker](https://github.com/JackWoo0831/Yolov7-tracker) : A simple multi-object tracker based on YOLO.
- [BoxMOT](https://github.com/mikel-brostrom/boxmot) : A multi-object tracker for computer vision.















