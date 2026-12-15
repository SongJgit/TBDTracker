#!/bin/bash

DATASET_CFG="dancetrack-val"
TRACKER_CFG="bytetrack"
EVAL_YAML="DanceTrack"

CFG_OPTIONS="tracker.motion_format=knet"


declare -a MOTION_MODEL_PATHS=(
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.02_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.93332.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.02_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=9-valAR=0.93602.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.02_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=14-valAR=0.93629.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.02_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=19-valAR=0.93298.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.02_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=24-valAR=0.93644.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.02_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=29-valAR=0.93045.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.001_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.99880.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.001_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=9-valAR=0.99887.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.001_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=14-valAR=0.99884.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.001_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=19-valAR=0.99891.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.001_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=24-valAR=0.99887.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.001_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=29-valAR=0.99891.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98727.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=9-valAR=0.98757.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=14-valAR=0.98786.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=19-valAR=0.98779.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=24-valAR=0.98749.ckpt"
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=29-valAR=0.98751.ckpt"
)

declare -a SAVE_FOLDERS=(
"fromdet-VSMMoDEPKNet-002-93332-WH"
"fromdet-VSMMoDEPKNet-002-93602-WH"
"fromdet-VSMMoDEPKNet-002-93629-WH"
"fromdet-VSMMoDEPKNet-002-93298-WH"
"fromdet-VSMMoDEPKNet-002-93644-WH"
"fromdet-VSMMoDEPKNet-002-93045-WH"
"fromdet-VSMMoDEPKNet-0001-99880-WH"
"fromdet-VSMMoDEPKNet-0001-99887-WH"
"fromdet-VSMMoDEPKNet-0001-99884-WH"
"fromdet-VSMMoDEPKNet-0001-99891-WH"
"fromdet-VSMMoDEPKNet-0001-99887-WH1"
"fromdet-VSMMoDEPKNet-0001-99891-WH1"
"fromdet-VSMMoDEPKNet-001-98727-WH"
"fromdet-VSMMoDEPKNet-001-98757-WH"
"fromdet-VSMMoDEPKNet-001-98786-WH"
"fromdet-VSMMoDEPKNet-001-98779-WH"
"fromdet-VSMMoDEPKNet-001-98749-WH"
"fromdet-VSMMoDEPKNet-001-98751-WH"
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
        --eval_yaml "$EVAL_YAML" \
        --save_folder "$SAVE_FOLDER" \
        file \

    if [ $? -ne 0 ]; then
        echo "❌ Error: $i $SAVE_FOLDER"
        # 可选：失败后退出（注释则继续）
        # exit 1
    else
        echo "✅ $i Successfully:$SAVE_FOLDER"
    fi
done

echo "All done"
