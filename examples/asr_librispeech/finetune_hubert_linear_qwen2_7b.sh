#!/bin/bash
# export PYTHONPATH=/root/whisper:$PYTHONPATH
#export PYTHONPATH=/root/fairseq:$PYTHONPATH
export PYTHONPATH=/data/zhengjie/research/SLAM-LLM/src:/usr/local/lib/python3.10/dist-packages:/usr/lib/python3/dist-packages:/usr/lib/python3.10/dist-packages:/data/zhengjie/research/fairseq/:$PYTHONPATH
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

speech_encoder_path=/data/zhengjie/research/fairseq/examples/hubert/exp/finetune_hubert_hkust/checkpoints/checkpoint_best.pt
# speech_encoder_path=/data/zhengjie/research/fairseq/examples/hubert/exp/finetune_hubert_aishell_20250106_freeze_finetune_updates1w_max_update_6w/checkpoints/checkpoint_best.pt
# projector_path=/data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinesehubert-finetune-wo-context-20241228/asr_epoch_4_step_1230/pytorch_model.bin
llm_path=/data/zhengjie/research/SLAM-LLM/models/Qwen2-7B/
train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/hkust_train_wi_context.jsonl
val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/hkust_dev_wi_context.jsonl
# train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_train.jsonl
# val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_dev.jsonl

output_dir=/data/zhengjie/research/SLAM-LLM/models/SLAM-hotwords-ASR/hotwords_more_training_ablation/Qwen2-7b-hkust-hotwords_more-linear-steplrwarmupkeep1e-4-hubertlarge-finetune-wi-hwcblora-$(date +"%Y%m%d")
#  output_dir=/data/zhengjie/research/SLAM-LLM/models/SLAM-slotted-ASR/Qwen2-7b-aishell-baseline-promptbias-linear-hubertlarge-finetune-lora-output-from-scratch-$(date +"%Y%m%d")

export HYDRA_FULL_ERROR=1
hydra_args="
hydra.run.dir=$output_dir \
++model_config.llm_name=qwen2-7b \
++model_config.llm_path=$llm_path \
++model_config.llm_dim=3584 \
++model_config.encoder_name=hubert \
++model_config.normalize=true \
++dataset_config.normalize=true \
++model_config.encoder_projector_ds_rate=5 \
++model_config.encoder_path=$speech_encoder_path \
++model_config.encoder_dim=1024 \
++model_config.encoder_type=finetune \
++model_config.encoder_projector=linear \
++dataset_config.dataset=speech_dataset \
++dataset_config.train_data_path=$train_data_path \
++dataset_config.val_data_path=$val_data_path \
++dataset_config.distractor_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/word_freq.txt \
++dataset_config.file=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hotwords_more_dataset.py:get_speech_dataset \
++dataset_config.num_distractors=150 \
++dataset_config.prompt_template_path=$output_dir/prompt_template.txt \
++dataset_config.infer_type=bias \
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
++train_config.batch_size_training=3 \
++train_config.val_batch_size=8 \
++train_config.num_workers_dataloader=64 \
++train_config.output_dir=$output_dir \
++train_config.use_peft=true \
++train_config.peft_config.target_modules=["q_proj","v_proj"] \
++metric=acc \
++log_config.use_wandb=False \
++log_config.wandb_exp_name=hkust_hubert_finetune_Qwen2-7b-Pretrain-SLAM-LLM-wo-context-lora \
++log_config.log_file=/data/zhengjie/research/SLAM-LLM/wandb/hkust_hubert_finetune_Qwen2-7b-Pretrain-SLAM-LLM-wo-context-lora.log
"

# ++dataset_config.distractor_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/word_freq.txt \
# ++dataset_config.file=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hotwords_more_dataset.py:get_speech_dataset \
# ++dataset_config.num_distractors=150 \

deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port=29503 \
    $code_dir/deepspeed_finetune_asr.py \
    $hydra_args
    # --num_gpus=4 \
    # --num_nodes=1 \

