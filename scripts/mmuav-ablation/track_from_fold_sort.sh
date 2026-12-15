DATASET_CFG="MMUAV-ablation"
DETECTED_FOLDER="./results_detected/mmuav-ablation/train"
EVAL_YAML="MMUAV-ablation"

TRACKER_CFG="sort"
MIN_AREA=10
CFG_OPTIONS_PLUS_ARRAY=("tracker.track_thresh=0.3" "tracker.init_thresh=0.4" "tracker.track_buffer=60")

SAVE_FOLDER="fromdet-KF"

# 执行跟踪命令
python track.py \
    --dataset "$DATASET_CFG" \
    --tracker "$TRACKER_CFG" \
    --min_area "$MIN_AREA" \
    --cfg_options "${CFG_OPTIONS_PLUS_ARRAY[@]}" \
    --eval_yaml "$EVAL_YAML" \
    --save_folder "$SAVE_FOLDER" \
    file \
    --detected_folder "$DETECTED_FOLDER"
