# How to Use TBDTracker

[中文版本](how_to_use_zh.md)

This guide walks through the full pipeline: **prepare paths → prepare dataset → detect → track → evaluate**.

---

## 1. Requirements & Installation

- Python >= 3.10, Linux / macOS / Windows
- PyTorch >= 1.10

```bash
pip install -e .
```

Optional, only needed for learning-aided Kalman filters (KNet / SKNet / SIKNet / PKNet):

- Install [FilterNet](https://github.com/SongJgit/filternet)

### 1.1 Weights & Precomputed Detections (OpenXLab)

Detector weights and the precomputed DanceTrack detections are hosted in the OpenXLab dataset repo
[`SongJ/TBDTracker`](https://openxlab.org.cn/datasets/SongJ/TBDTracker):

```
/weights/detector_weights/*.pt                       # detector weights
/results_detected/dance/val/<seq>/det/det.txt        # DanceTrack val detections
```

```bash
pip install -U openxlab
openxlab login                 # paste the AK / SK of your OpenXLab account

cd TBDTracker                  # repository root

# 1) detector weights (~2.3 GB)
openxlab dataset download --dataset-repo SongJ/TBDTracker --source-path /weights --target-path .
cp -r ./SongJ___TBDTracker/weights/. ./weights/
rm -rf ./SongJ___TBDTracker

# 2) precomputed DanceTrack detections (~12 MB)
openxlab dataset download --dataset-repo SongJ/TBDTracker --source-path /results_detected --target-path .
cp -r ./SongJ___TBDTracker/results_detected/. ./results_detected/
rm -rf ./SongJ___TBDTracker
```

Notes:

- The CLI always unpacks under `<target-path>/SongJ___TBDTracker/`, hence the `cp` + `rm` above.
- `openxlab dataset info` cannot list files of a repo that requires login (the SDK uses an unauthenticated
  context); verify with the `download` command above or on the web page instead.
- Once the detections are in place, **skip §5.1 and go straight to §5.2 (track)**.
- Individual files can be fetched the same way, e.g.
  `--source-path /weights/detector_weights/yolox_x_dancetrack_ablation.pt`.

### 1.2 Datasets (OpenXLab)

The two benchmarks used in this guide are hosted on OpenXLab as archives:

| Archive | Size | Extracts to |
| :--- | ---: | :--- |
| `/datasets/DanceTrack.zip` | 18.0 GB | `${COMMON_ROOT}/DanceTrack/{train,val,test}` |
| `/datasets/SNMOT.zip` | 18.5 GB | `${COMMON_ROOT}/SNMOT/{train,test,labels}` |

```bash
cd ${COMMON_ROOT}              # e.g. /data/MOT_Datasets (create it if needed)

# DanceTrack (~18 GB)
openxlab dataset download --dataset-repo SongJ/TBDTracker \
    --source-path /datasets/DanceTrack.zip --target-path .
unzip -q ./SongJ___TBDTracker/datasets/DanceTrack.zip -d .
rm -rf ./SongJ___TBDTracker

# SNMOT (~18.5 GB)
openxlab dataset download --dataset-repo SongJ/TBDTracker \
    --source-path /datasets/SNMOT.zip --target-path .
unzip -q ./SongJ___TBDTracker/datasets/SNMOT.zip -d .
rm -rf ./SongJ___TBDTracker
```

Both archives contain the top-level folder, so `-d .` gives exactly the roots expected by
[`paths/paths.yaml`](../paths/paths.yaml):

```yaml
ORIGIN_DATAROOT_DANCETRACK: '${COMMON_ROOT}/DanceTrack'
ORIGIN_DATAROOT_SNMOT:      '${COMMON_ROOT}/SNMOT'
```

#### MOT → YOLO conversion (needed to train/finetune a detector)

The archives ship the original MOT layout. YOLOX training expects the YOLO layout
(`images/`, `labels/`, plus a `<split>.txt` index), which
[`tools/convert_StandardMOT_to_yolo.py`](../tools/convert_StandardMOT_to_yolo.py) generates:

```bash
# run from the repository root: the index is written to ./datasets/<dataset>/<split>.txt
python tools/convert_StandardMOT_to_yolo.py --data_root ${COMMON_ROOT}/DanceTrack --split train --generate_imgs
python tools/convert_StandardMOT_to_yolo.py --data_root ${COMMON_ROOT}/DanceTrack --split val   --generate_imgs

python tools/convert_StandardMOT_to_yolo.py --data_root ${COMMON_ROOT}/SNMOT     --split train --generate_imgs
python tools/convert_StandardMOT_to_yolo.py --data_root ${COMMON_ROOT}/SNMOT     --split test  --generate_imgs
```

Output per split (produces exactly the layout the official YOLOX configs expect):

```
${COMMON_ROOT}/DanceTrack/images/val/dancetrack0004/00000001.jpg   # symlink to val/../img1
${COMMON_ROOT}/DanceTrack/labels/val/dancetrack0004/00000001.txt   # "cls xc yc w h", normalised
./datasets/DanceTrack/val.txt                                      # absolute-path index
```

Notes:

- `--generate_imgs` creates the `images/` symlinks; omit it if you only need the labels.
- DanceTrack `test` has no `gt/gt.txt` (annotations withheld), so conversion covers `train` / `val`
  only; this is also why `images/` and `labels/` are **not** shipped in the archive — symlinks would
  break after extraction, so the step above recreates them in place.
- The conversion is only needed when you train or finetune a detector. With the pre-trained weights
  from §1.1 you can go straight to §5.1 detect.

Other notes:

- Archived uncompressed (`zip -0`): JPEG frames do not compress, so this costs no size and unpacks fast.
- Also excluded: DanceTrack's `images/` + `labels/`, and the third-party `bytetrack_models/` /
  `centernet_models/`; SNMOT's duplicated `*.zip` archives. SNMOT `labels/` is kept.
- SNMOT ships per-sequence `det/det.txt`, so `detect.py` is not needed for it — that is why
  `DET_DATAROOT_SNMOT` points into the dataset itself.
- DanceTrack and SoccerNet are distributed under their own licences; check them before redistribution
  or commercial use.

---

## 2. Configure Paths (do this first)

All dataset and result paths live in **`paths/paths.yaml`**. When you move the project to a new machine, **edit only this file** — no changes needed in `configs/data_cfg/*.yaml` or `configs/eval_cfg/*.yaml`.

```yaml
# paths/paths.yaml (excerpt)
COMMON_ROOT:    '/data/MOT_Datasets'                    # original datasets prefix
DETECTIONS_ROOT: '${PROJECT_ROOT}/results_detected'     # detection results prefix

ORIGIN_DATAROOT_DANCETRACK: '${COMMON_ROOT}/DanceTrack' # ground-truth dataset
DET_DATAROOT_DANCETRACK:    '${DETECTIONS_ROOT}/dance'  # detection results
```

| Prefix | Meaning | Referenced by |
| :----- | :------ | :------------ |
| `ORIGIN_DATAROOT_<DS>` | Original dataset (ground truth) | `data_cfg.DATASET_ROOT`, `eval_cfg.data_root` |
| `DET_DATAROOT_<DS>` | Detection results root | `data_cfg.RESULTS_DETECTED`, scripts `SAVE_DIR` / `DETECTED_FOLDER` |

Rules:

- Config files use `${KEY}` placeholders; `paths/path_resolver.py` expands them at load time.
- `${PROJECT_ROOT}` = repository root (override with the `PROJECT_ROOT` env var).
- Any key can be overridden per-run via an environment variable of the same name:

  ```bash
  export DET_DATAROOT_DANCETRACK=/data2/results_detected/dance
  ```

---

## 3. Prepare the Dataset

Each `ORIGIN_DATAROOT_<DS>` must follow the standard MOT layout:

```
${COMMON_ROOT}/DanceTrack/
├── val/
│   ├── dancetrack0004/
│   │   ├── img1/            # 000001.jpg, 000002.jpg, ...
│   │   ├── gt/
│   │   │   └── gt.txt       # <frame>,<id>,<x>,<y>,<w>,<h>,<conf>,<class>,<vis>
│   │   ├── det/             # (optional) official detections
│   │   └── seqinfo.ini
│   └── ...
└── seqmaps/                 # (optional)
```

Convert a standard MOT dataset to the YOLO-style layout used for training detectors:

```bash
python tools/convert_StandardMOT_to_yolo.py --data_root /data/MOT_Datasets/DanceTrack --split val --generate_imgs
```

Optional: build a half train/val split:

```bash
python tools/half_dataset.py --source /data/MOT_Datasets/DanceTrack/train copy
# result -> /data/MOT_Datasets/DanceTrack-tr50-val50
```

---

## 4. Pipeline Overview

Detection and tracking are decoupled so the detector runs **once** and every tracker reuses the same detections (recommended):

```
detect.py  ──►  results_detected/<ds>/<split>/<seq>/det/det.txt
                       │
track.py   ◄───────────┘   ──►  results_tracked/<dataset>/<tracker>/<save_folder>/<split>/
                                       │
eval       ◄──────────────────────────┘   ──►  .../<split>/trackeval/
```

Three equivalent workflows:

1. End-to-end: detection → tracking → evaluation
2. Two-stage: (detection + tracking) → evaluation
3. **Modular (recommended)**: precomputed detection → (tracking + evaluation)

---

## 5. Step-by-Step (DanceTrack example)

### 5.1 Detect

```bash
sh ./scripts/dancetrack/dance_detect.sh
```

Or call `detect.py` directly — it reads `configs/data_cfg/<name>.yaml` and falls back to `RESULTS_DETECTED` for the output directory:

```bash
python detect.py \
    --dataset dancetrack-val \
    --detector yolox \
    --weights ./weights/detector_weights/yolox_x_dancetrack_ablation.pt \
    --yolox_exp_file ./tracker/detectors/yolox_utils/yolox_x_ablation.py \
    --conf_thresh 0.1 --nms_thresh 0.7 \
    --device 0
```

Key arguments:

| Argument | Default | Description |
| :------- | :------ | :---------- |
| `--dataset` | *(required)* | Name of a config in `configs/data_cfg/`, e.g. `dancetrack-val` |
| `--detector` | `yolo` | Detector family (`yolo`, `yolox`, ...) |
| `--weights` | `./weights/best.pt` | Detector checkpoint |
| `--save_dir` | from `RESULTS_DETECTED` | Where to write detections |
| `--conf_thresh` / `--nms_thresh` | `0.1` / `0.7` | Confidence and NMS thresholds |
| `--device` | `0` | CUDA device index, or `cpu` |
| `--save_images` / `--save_videos` | off | Visualize detections |

Detections are written to `${DET_DATAROOT_DANCETRACK}/val/<seq>/det/det.txt`.

### 5.2 Track + Evaluate

```bash
sh ./scripts/dancetrack/track_from_fold_byte_knet.sh
```

Or call `track.py` directly:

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

Key arguments:

| Argument | Description |
| :------- | :---------- |
| `--dataset` | Config name in `configs/data_cfg/` |
| `--tracker` | Tracker config in `configs/tracker_cfg/`: `sort`, `bytetrack`, `botsort`, `ocsort`, `sparsetrack`, `hybridsort`, `improassoc`, `tracktrack` |
| `--cfg_options` | Override any tracker config field, e.g. `tracker.motion_format=knet` |
| `--motion_model_path` | Checkpoint of a learning-aided filter (FilterNet `.ckpt`) |
| `--motion_model_type` | `knet` (per-tracklet forward) or `knet_batched` (batched forward, ~2–3× faster) |
| `--motion_model_device` | `cpu` (default) or `cuda` |
| `--eval_yaml` | Config name in `configs/eval_cfg/`; if set, evaluation runs automatically after tracking |
| `--save_folder` | Sub-folder name under `results_tracked/<dataset>/<tracker>/` |
| `--min_area` | Drop boxes smaller than this area (default 150) |
| `--save_images` / `--save_videos` | Save visualizations |
| `file` / `detector` | Sub-command: read precomputed detections (`file --detected_folder ...`) or run the detector online (`detector`) |

Outputs:

```
results_tracked/dancetrack-val/bytetrack/fromdet-KF/val/
├── <seq>.txt                    # MOT-format tracking results
├── configs/                     # dataset_cfg / tracker_cfg / eval cfg snapshots
└── trackeval/                   # evaluation results (if --eval_yaml given)
```

### 5.3 Evaluate Only

To re-evaluate existing tracking results, edit `trackers_folder` in `configs/eval_cfg/<name>.yaml`, then:

```bash
sh ./scripts/eval.sh          # uses configs/eval_cfg/DanceTrack.yaml
# or
python run_custom_dataset_eval.py --config_path configs/eval_cfg/DanceTrack.yaml
```

Results are written to `<trackers_folder>/trackeval/` and printed as a table:

```
+---------+--------+--------+--------+--------+--------+--------+
|  Class  |   HOTA |   DetA |   AssA |   MOTA |   IDF1 |   IDSW |
+=========+========+========+========+========+========+========+
|  valid  | 53.072 | 76.447 | 36.998 | 91.964 | 56.685 |   1693 |
+---------+--------+--------+--------+--------+--------+--------+
```

---

## 6. Motion Models

Switch the motion model of any tracker with `--cfg_options tracker.motion_format=<name>`:

| Category | Values |
| :------- | :----- |
| Classic Kalman | `sort`, `byte`, `botsort`, `ocsort`, `strongsort`, `sparse`, `ucmc`, `tracktrack`, `hybridsort`, `improassoc` |
| Learning-aided (KNet family) | `knet`, `knet_batched` |

KNet example:

```bash
python track.py --dataset dancetrack-val --tracker bytetrack \
    --cfg_options tracker.motion_format=knet \
    --motion_model_path /path/to/KNet.ckpt \
    --motion_model_type knet_batched \
    --eval_yaml DanceTrack --save_folder fromdet-KNet \
    file --detected_folder ./results_detected/dance/val
```

Notes:

- `knet` runs one forward pass per tracklet; `knet_batched` batches all tracklets in a phase (~2–3× faster, identical metrics). See [batched_motion_model_acceleration.md](batched_motion_model_acceleration.md).
- `--motion_model_path` requires FilterNet to be installed.

---

## 7. Ready-Made Scripts

Scripts are grouped by dataset under `scripts/`:

```
scripts/
├── dancetrack/      # detect + track (KF / KNet / YOLO11 ...)
├── antiuav/  mmuav/  bisai/  snmot/  track_drone/  track_drone_semi/  mmuav-ablation/
├── eval.sh          # evaluation only
├── mot17_detect.sh  mot20_detect.sh
└── track_from_fold_mot17.sh  track_from_fold_mot20.sh  ...
```

Naming convention: `track_from_fold_<tracker>[_<motion>].sh`, e.g.

- `track_from_fold_byte.sh` — ByteTrack + original Kalman filter
- `track_from_fold_byte_knet.sh` — ByteTrack + KNet
- `track_from_fold_byte_knet_batched_fullval.sh` — ByteTrack + batched KNet (full-val FPS benchmark)

Edit the variables at the top of each script (`DATASET_CFG`, `TRACKER_CFG`, `EVAL_YAML`, `DETECTED_FOLDER`, `MOTION_MODEL_PATHS`) before running. Most scripts loop over several checkpoints and write each run into its own `SAVE_FOLDER`.

---

## 8. Available Configs

- **Datasets** — `configs/data_cfg/`: `dancetrack-val`, `dancetrack-train`, `soccernet-test`, `mot17-half-val`, `mot17-half-train`, `mot20-half-val`, `mot20-half-train`, `AntiUAV-val`, `AntiUAV-train`, `MMUAV-test`, `MMUAV-train`, `MMUAV-ablation`, `TrackDrone-test`, `TrackDrone-train`, `Semi-val`, `bisai`, ...
- **Trackers** — `configs/tracker_cfg/`: `sort`, `bytetrack`, `botsort`, `ocsort`, `sparsetrack`, `hybridsort`, `improassoc`, `tracktrack`
- **Evaluation** — `configs/eval_cfg/`: `DanceTrack`, `SNMOT`, `MOT17_half-val`, `MOT20_half-val`, `AntiUAV`, `MMUAV-*`, `TrackDrone-*`, `Semi-val`, ...

---

## 9. FAQ

**Q: `FileNotFoundError` on the dataset path.**
Edit `paths/paths.yaml` — it is the only file you need to change on a new machine.

**Q: Detection file not found / empty.**
Check that `DET_DATAROOT_<DS>` in `paths.yaml` points to where `detect.py` wrote its output, or pass `--detected_folder` explicitly. Missing detections degrade gracefully to empty frames but will ruin metrics.

**Q: `filternet` import error when using `--motion_model_path`.**
Install [FilterNet](https://github.com/SongJgit/filternet), or drop `--motion_model_path` to fall back to the classic Kalman filter.

**Q: How do I add a new dataset?**
1. Put it under `${COMMON_ROOT}/<name>` in standard MOT layout.
2. Add `ORIGIN_DATAROOT_<NAME>` / `DET_DATAROOT_<NAME>` to `paths/paths.yaml`.
3. Create `configs/data_cfg/<name>.yaml` and `configs/eval_cfg/<Name>.yaml` (copy an existing pair and adjust).
4. Run `detect.py` → `track.py` with the new names.
