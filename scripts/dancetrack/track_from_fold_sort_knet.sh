
DATASET_CFG="dancetrack-val"
TRACKER_CFG="sort"
EVAL_YAML="DanceTrack"
DETECTED_FOLDER="./results_detected/dance/val"

CFG_OPTIONS="tracker.motion_format=knet"

declare -a MOTION_MODEL_PATHS=(
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_NBWH_CXCYWH/KNetArch2_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98496.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_NBWH_CXCYWH/KNetArch2_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=9-valAR=0.98631.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_NBWH_CXCYWH/KNetArch2_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=14-valAR=0.98637.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_NBWH_CXCYWH/KNetArch2_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=19-valAR=0.98751.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_NBWH_CXCYWH/KNetArch2_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=24-valAR=0.98781.ckpt"
)

declare -a SAVE_FOLDERS=(
"fromdet-KNet-001-98496-WH"
"fromdet-KNet-001-98631-WH"
"fromdet-KNet-001-98637-WH"
"fromdet-KNet-001-98751-WH"
"fromdet-KNet-001-98781-WH"
)



if [ ${#SAVE_FOLDERS[@]} -ne ${#MOTION_MODEL_PATHS[@]} ]; then
    echo "Error: Length of SAVE_FOLDERS and MOTION_MODEL_PATHS is not equal"
    exit 1
fi

for ((i=0; i<${#SAVE_FOLDERS[@]}; i++)); do
    SAVE_FOLDER="${SAVE_FOLDERS[i]}"
    MOTION_MODEL_PATH="${MOTION_MODEL_PATHS[i]}"

    echo "====================================="
    echo "Current $i"
    echo "SAVE_FOLDER: $SAVE_FOLDER"
    echo "MOTION_MODEL_PATH: $MOTION_MODEL_PATH"
    echo "====================================="

    # 执行跟踪命令
    python track.py \
        --dataset "$DATASET_CFG" \
        --tracker "$TRACKER_CFG" \
        --cfg_options $CFG_OPTIONS \
        --motion_model_path "$MOTION_MODEL_PATH" \
        --eval_yaml "$EVAL_YAML" \
        --save_folder "$SAVE_FOLDER" \
        file \
        --detected_folder "$DETECTED_FOLDER"

    if [ $? -ne 0 ]; then
        echo "❌ Error: $i $SAVE_FOLDER"
        # 可选：失败后退出（注释则继续）
        # exit 1
    else
        echo "✅ $i Successfully:$SAVE_FOLDER"
    fi
done

echo "All done"
