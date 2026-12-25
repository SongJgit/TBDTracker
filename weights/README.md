# Detector weights

Recommended: download the weights from the OpenXLab dataset repo
[`SongJ/TBDTracker`](https://openxlab.org.cn/datasets/SongJ/TBDTracker) — see
[`docs/how_to_use_en.md`](../docs/how_to_use_en.md) §1.1 (中文见
[`docs/how_to_use_zh.md`](../docs/how_to_use_zh.md) §1.1).

```bash
openxlab dataset download --dataset-repo SongJ/TBDTracker --source-path /weights --target-path .
cp -r ./SongJ___TBDTracker/weights/. ./weights/ && rm -rf ./SongJ___TBDTracker
```

Files expected under `weights/detector_weights/`:

| File | Size | Used by |
| :--- | :--- | :------ |
| `yolox_x_dancetrack_ablation.pt` | 792 MB | DanceTrack |
| `yolox_x_MOT17_ablation.pt` | 792 MB | MOT17 |
| `yolox_x_MOT20_ablation.pt` | 792 MB | MOT20 |
| `yolo12_n_AntiUAV_1600_ablation.pt` | 11 MB | AntiUAV / MMUAV |

Alternative original sources (Google Drive, kept for reference):

- `yolox_x_MOT17_ablation.pt`: [bytetrack_ablation.pth.tar](https://drive.google.com/uc?id=1iqhM-6V_r1FpOlOzrdP_Ejshgk0DxOob)
- `yolox_x_MOT20_ablation.pt`: [mot20_half.pth.tar](https://drive.usercontent.google.com/download?id=1H1BxOfinONCSdQKnjGq0XlRxVUo_4M8o%22)
- `yolox_x_dancetrack_ablation.pt`: [dancetrack](https://drive.google.com/uc?id=1ZKpYmFYCsRdXuOL60NRuc7VXAFYRskXB)
