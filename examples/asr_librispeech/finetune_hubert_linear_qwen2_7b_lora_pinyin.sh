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

stage=3

# speech_encoder_path=/data/zhengjie/research/fairseq/examples/hubert/exp/finetune_hubert_hkust/checkpoints/checkpoint_best.pt
speech_encoder_path=/data/zhengjie/research/fairseq/examples/hubert/exp/finetune_hubert_magicdata-ramc/checkpoints/checkpoint_best.pt
# speech_encoder_path=/data/zhengjie/research/SLAM-LLM/models/whisper-large-v3.pt
# speech_encoder_path=/data/zhengjie/research/fairseq/examples/hubert/exp/finetune_hubert_aishell_20250106_freeze_finetune_updates1w_max_update_6w/checkpoints/checkpoint_best.pt
llm_path=/data/zhengjie/research/SLAM-LLM/models/Qwen2-1.5B/

if [ $stage -eq 1 ]; then
    echo "stage 1: input speech, output pinyin"
    # hkust
    # projector_path=/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-wenetspeech-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-predict-stage1-20250105/asr_epoch_1_step_5000/pytorch_model.bin
    # train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_magicdata/datasets/hkust_wo_st/pinyin/hkust_train_pinyin4qwen.jsonl
    # val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_magicdata/datasets/hkust_wo_st/pinyin/hkust_dev_pinyin4qwen.jsonl
    
    # wenetspeech
    # train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/wenetspeech/wenetspeech_train_l_pinyin.jsonl
    # val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/wenetspeech/wenetspeech_dev_pinyin.jsonl
    # aishell
    # projector_path=/data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-aishell-linear-steplrwarmupkeep1e-4-hubertlarge-finetune-20250111/asr_epoch_4_step_1372/pytorch_model.bin
    # train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_train_pinyin4qwen.jsonl
    # val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_dev_pinyin4qwen.jsonl
    # magicdata
    # train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/magicdata/train_abs_pinyin.jsonl
    train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/merge/train_pinyin.jsonl
    # val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/magicdata/dev_abs_pinyin.jsonl
    # val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/merge/dev_pinyin.jsonl
    val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/wenetspeech/wenetspeech_dev_pinyin.jsonl
fi


if [ $stage -eq 3 ]; then
    echo "stage 3: input speech, output pinyin and text"

    # merge
    train_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/wenetspeech/wenetspeech_train_l_pinyin.jsonl
    val_data_path=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/merge/balanced_dev_pinyin.jsonl
fi

output_dir=/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-1.5b-wenetspeech_large-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-balance_dev_add50w-$(date +"%Y%m%d")
# output_dir=/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-$(date +"%Y%m%d")

export HYDRA_FULL_ERROR=1
hydra_args="
hydra.run.dir=$output_dir \
++model_config.llm_name=qwen2-1.5b \
++model_config.llm_path=$llm_path \
++model_config.llm_dim=1536 \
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
++dataset_config.file=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/predict_pinyin_dataset.py:get_speech_dataset \
++dataset_config.prompt_template_path=$output_dir/prompt_template.txt \
++train_config.model_name=asr \
++train_config.num_epochs=2 \
++train_config.enable_deepspeed=true \
++train_config.freeze_encoder=true \
++train_config.freeze_llm=true \
++train_config.batching_strategy=custom \
++train_config.warmup_steps=5000 \
++train_config.total_steps=1000000 \
++train_config.lr=1e-5 \
++train_config.validation_interval=10000 \
++train_config.batch_size_training=4 \
++train_config.val_batch_size=4 \
++train_config.num_workers_dataloader=8 \
++train_config.output_dir=$output_dir \
++train_config.use_peft=true \
++train_config.peft_config.target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"] \
++metric=acc \
++log_config.use_wandb=False \
++log_config.wandb_project_name=SLAM-Cot-ASR \
++log_config.wandb_exp_name=magicdata-hubert_finetune_pinyin-predict-stage3-simple-prompt-lora-hybridoutput-from-scratch \
++log_config.log_file=/data/zhengjie/research/SLAM-LLM/wandb/magicdata-hubert_finetune_pinyin-predict-stage3-simple-prompt-lora-hybridoutput-from-scratch.log
"
# ++model_config.projector_from_pretrain=$projector_path \

deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port=29503 \
    $code_dir/deepspeed_finetune_asr.py \
    $hydra_args
    # --num_gpus=4 \
    # --num_nodes=1 \