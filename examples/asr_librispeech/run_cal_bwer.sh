#!/bin/bash

BASE_DIR=/data/zhengjie/research/SLAM-LLM/models/SLAM-hotwords-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-hubertfinetune-wi-multicb-wi-lora-20250218/asr_epoch_3_step_5184_best

HOTWORDS=datasets/hkust_wo_st/hotwords_wo_freq.txt
GT=datasets/hkust_wo_st/test_gt

SNR_LIST=("sweep_context_length_test_snr5" "sweep_context_length_test_snr10")
CTX_LIST=(0 100 200 300 400 500)

for snr in "${SNR_LIST[@]}"
do
    for ctx in "${CTX_LIST[@]}"
    do

        DIR=${BASE_DIR}/${snr}/ctx_${ctx}
        INPUT=${DIR}/test_decode.txt
        OUTPUT=${DIR}/bwer.txt

        echo "Processing ${snr} ctx_${ctx}"

        python local/cal_bwer.py \
        ${INPUT} \
        ${HOTWORDS} \
        ${GT} | tee ${OUTPUT}

    done
done