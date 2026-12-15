#!/bin/bash

DATASET_CFG="TrackDrone-train"
TRACKER_CFG="bytetrack"
DETECTED_FOLDER="/data/VisDroneMOT/VisDroneTrack/train"
EVAL_YAML="TrackDrone-train"

CFG_OPTIONS="tracker.motion_format=knet"




# declare -a MOTION_MODEL_PATHS=(
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.01_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=9-valAR=0.80355.ckpt"
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.01_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=14-valAR=0.88043.ckpt"
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.01_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=19-valAR=0.91598.ckpt"
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.01_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=24-valAR=0.92696.ckpt"
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.01_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=29-valAR=0.92853.ckpt"
# )
# declare -a MOTION_MODEL_PATHS=(
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.001_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=19-valAR=0.93615.ckpt"
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.001_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=24-valAR=0.93989.ckpt"
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.001_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=29-valAR=0.94192.ckpt"
# )
declare -a MOTION_MODEL_PATHS=(
    # "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.01_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=19-valAR=0.91598.ckpt"
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.01_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=24-valAR=0.92696.ckpt"
# "/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.01_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=29-valAR=0.92853.ckpt"
"/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.005_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=24-valAR=0.94081.ckpt"
"/data/Project/FIlters/filternet-dev/runs/TrackDrone_msl50_0.005_CXCYWH/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=29-valAR=0.94283.ckpt"
)
# declare -a SAVE_FOLDERS=(
# "fromdet-PKNet-001-80355-WH"
# "fromdet-PKNet-001-88043-WH"
# "fromdet-PKNet-001-91598-WH"
# "fromdet-PKNet-001-92696-WH"
# "fromdet-PKNet-001-92853-WH"
# )
# declare -a SAVE_FOLDERS=(
# "fromdet-PKNet-0001-93615-WH"
# "fromdet-PKNet-0001-93989-WH"
# "fromdet-PKNet-0001-94192-WH"
# )
declare -a SAVE_FOLDERS=(
# "fromdet-PKNet-001-91598-WH1"
# "fromdet-PKNet-001-92696-WH1"
# "fromdet-PKNet-001-92853-WH1"
"fromdet-PKNet-0005-94081-WH1"
"fromdet-PKNet-0005-94283-WH1"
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
        --cfg_options "$CFG_OPTIONS" \
        --motion_model_path "$MOTION_MODEL_PATH" \
        --min_area 10 \
        --save_videos \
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
