#!/bin/bash

# ====================== 公共参数 ======================
DATASET_CFG="MMUAV-ablation"
DETECTED_FOLDER="./results_detected/mmuav-ablation/train"
EVAL_YAML="MMUAV-ablation"
MIN_AREA=10 # 小目标的特殊设定
BASE_SAVE_DIR="./results"

# 通用基础参数
COMMON_ARGS=(
    --dataset "$DATASET_CFG"
    --min_area "$MIN_AREA"
    --eval_yaml "$EVAL_YAML"
    file
    --detected_folder "$DETECTED_FOLDER"
)

# ====================== 定义所有要运行的 tracker ======================
# declare -a TRACKER_LIST=(
#     # 格式：tracker名称 save后缀 cfg配置(空格用,分隔)
#     "bytetrack      fromdet-KF                tracker.track_thresh_low=0.05,tracker.init_thresh=0.4,tracker.track_buffer=30,tracker.track_thresh_high=0.3"
#     "hybridsort     fromdet-KF                tracker.track_thresh_low=0.05,tracker.init_thresh=0.4,tracker.track_buffer=30,tracker.track_thresh_high=0.3"
#     "improassoc     fromdet-KF                tracker.track_thresh_low=0.05,tracker.init_thresh=0.4,tracker.track_buffer=30,tracker.track_thresh_high=0.3"
#     "ocsort         fromdet-KF                tracker.track_thresh_low=0.05,tracker.init_thresh=0.4,tracker.track_buffer=30,tracker.track_thresh_high=0.3"
#     "sort           fromdet-KF                tracker.track_thresh=0.3,tracker.init_thresh=0.4,tracker.track_buffer=30"
#     "sparsetrack    fromdet-KF                tracker.track_thresh_high=0.3,tracker.track_thresh_low=0.05,tracker.init_thresh=0.4,tracker.track_buffer=30"
# )
declare -a TRACKER_LIST=(
    # 格式：tracker名称 save后缀 cfg配置(空格用,分隔)
    "bytetrack      fromdet-30low0.05high0.1               tracker.track_buffer=30,tracker.track_thresh_low=0.05,tracker.track_thresh_high=0.1"
    "hybridsort     fromdet-30low0.05high0.1               tracker.track_buffer=30,tracker.track_thresh_low=0.05,tracker.track_thresh_high=0.1"
    "improassoc     fromdet-30low0.05high0.1               tracker.track_buffer=30,tracker.track_thresh_low=0.05,tracker.track_thresh_high=0.1"
    "ocsort         fromdet-30low0.05high0.1               tracker.track_buffer=30,tracker.track_thresh_low=0.05,tracker.track_thresh_high=0.1"
    "sort           fromdet-30low0.05high0.1               tracker.track_buffer=30,tracker.track_thresh_low=0.05,tracker.track_thresh_high=0.1"
    "sparsetrack    fromdet-30low0.05high0.1               tracker.track_buffer=30,tracker.track_thresh_low=0.05,tracker.track_thresh_high=0.1"
)

# ====================== 主循环：批量执行所有tracker ======================
for item in "${TRACKER_LIST[@]}"; do
    # 解析每一行
    TRACKER=$(echo "$item" | awk '{print $1}')
    SAVE_SUFFIX=$(echo "$item" | awk '{print $2}')
    CFG_STR=$(echo "$item" | awk '{print $3}')

    # 把逗号转回数组
    IFS=',' read -ra CFG_BASE <<< "$CFG_STR"

    echo -e "\n============================================================"
    echo "🚀 Run Tracker: $TRACKER"
    echo "📂 Save Path: $SAVE_SUFFIX"
    echo "⚙️ Base config: ${CFG_BASE[*]}"

    echo -e "============================================================\n"

    # ============== 普通模式 ==============
    SAVE_FOLDER="${SAVE_SUFFIX}-KF"
    python track.py \
        --tracker "$TRACKER" \
        --cfg_options "${CFG_BASE[@]}" \
        --save_folder "$SAVE_FOLDER" \
        "${COMMON_ARGS[@]}" \

    # 状态判断
    if [ $? -eq 0 ]; then
        echo -e "✅ [$TRACKER] Complete\n"
    else
        echo -e "❌ [$TRACKER] Failed, continuing to the next\n"
        continue
    fi
done

echo -e "\n🎉 All trackers completed!"
