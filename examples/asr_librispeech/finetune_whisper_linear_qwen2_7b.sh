#!/bin/bash
# export PYTHONPATH=/root/whisper:$PYTHONPATH
#export PYTHONPATH=/root/fairseq:$PYTHONPATH
export PYTHONPATH=/data/zhengjie/research/SLAM-LLM/src:/usr/local/lib/python3.10/dist-packages:/usr/lib/python3/dist-packages:/usr/lib/python3.10/dist-packages:$PYTHONPATH
#export CUDA_VISIBLE_DEVICES=4,5,6,7
export TOKENIZERS_PARALLELISM=false
# export CUDA_LAUNCH_BLOCKING=1
export OMP_NUM_THREADS=1

# debug setting for multiple gpus
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=ALL
# export TORCH_DISTRIBUTED_DEBUG=INFO

run_dir=/data/zhengjie/research/SLAM-LLM/
cd $run_dir
code_dir=examples/asr_librispeech

speech_encoder_path=/data/zhengjie/research/SLAM-LLM/models/whisper-large-v3.pt
llm_path=/data/zhengjie/research/SLAM-LLM/models/Qwen2-7B/
train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/librispeech/librispeech_train_slam_wi_context4qwen_detailed_sysprompt.jsonl
val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/librispeech/librispeech_dev_slam_wi_context4qwen_detailed_sysprompt.jsonl

output_dir=/data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-librispeech-linear-steplrwarmupkeep1e-4-whisperlarge-wi-context-wi-detailed-sysprompt-$(date +"%Y%m%d")

export HYDRA_FULL_ERROR=1
hydra_args="
hydra.run.dir=$output_dir \
++model_config.llm_name=qwen2-7b \
++model_config.llm_path=$llm_path \
++model_config.llm_dim=3584 \
++model_config.encoder_name=whisper \
++model_config.normalize=true \
++dataset_config.normalize=true \
++model_config.encoder_projector_ds_rate=5 \
++model_config.encoder_path=$speech_encoder_path \
++model_config.encoder_dim=1280 \
++model_config.encoder_type=finetune \
++model_config.encoder_projector=linear \
++dataset_config.dataset=speech_dataset \
++dataset_config.train_data_path=$train_data_path \
++dataset_config.val_data_path=$val_data_path \
++dataset_config.input_type=mel \
++dataset_config.mel_size=128 \
++train_config.model_name=asr \
++train_config.num_epochs=4 \
++train_config.enable_deepspeed=true \
++train_config.freeze_encoder=true \
++train_config.freeze_llm=true \
++train_config.batching_strategy=custom \
++train_config.warmup_steps=1000 \
++train_config.total_steps=100000 \
++train_config.lr=1e-4 \
++train_config.validation_interval=2000 \
++train_config.batch_size_training=5 \
++train_config.val_batch_size=5 \
++train_config.num_workers_dataloader=4 \
++train_config.output_dir=$output_dir \
++metric=acc \
++log_config.wandb_exp_name=whisperlarge_qwen2-7b-Pretrain-SLAM-LLM-wi-context-detailed-sysprompt \
++log_config.log_file=/data/zhengjie/research/SLAM-LLM/wandb/librispeech_whisperlarge_qwen2-7b-Pretrain-SLAM-LLM-wi-context-detailed-sysprompt.log
"

deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port=29503 \
    $code_dir/deepspeed_finetune_asr.py \
    $hydra_args
    # --num_gpus=4 \
    # --num_nodes=1 \

