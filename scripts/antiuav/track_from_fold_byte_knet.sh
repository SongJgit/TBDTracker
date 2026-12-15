#!/bin/bash
DATASET_CFG="AntiUAV-val"
TRACKER_CFG="bytetrack"
DETECTED_FOLDER="./results_detected/antiuav-half-1600/val"
EVAL_YAML="AntiUAV"
MIN_AREA=10
CFG_OPTIONS_PLUS_ARRAY=("tracker.track_thresh_low=0.05" "tracker.init_thresh=0.4" "tracker.track_buffer=60" "tracker.track_thresh_high=0.3")


declare -a SAVE_FOLDERS=(
    "fromdet-PKNet-005-80175-WH"
    "fromdet-PKNet-005-80595-WH"
    "fromdet-PKNet-005-81091-WH"
    "fromdet-PKNet-005-81422-WH"
    "fromdet-PKNet-005-77614-WH"
    "fromdet-PKNet-005-77354-WH"

)

declare -a MOTION_MODEL_PATHS=(
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.05_NBWH_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=4-valAR=0.80175.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.05_NBWH_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=9-valAR=0.80595.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.05_NBWH_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=14-valAR=0.81091.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.05_NBWH_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=19-valAR=0.81422.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.05_NBWH_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=24-valAR=0.77614.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.05_NBWH_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=29-valAR=0.77354.ckpt"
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
        --min_area "$MIN_AREA" \
        --cfg_options "${CFG_OPTIONS_PLUS_ARRAY[@]}" \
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
