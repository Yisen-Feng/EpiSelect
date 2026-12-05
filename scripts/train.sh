#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" train
export CUDA_VISIBLE_DEVICES=${TRAIN_GPUS:-0,1,2,3}
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
export NPROC_PER_NODE=${NPROC_PER_NODE:-${#devices[@]}}
export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29600}
ARGS=(rlhf --max_steps "${MAX_STEPS:--1}" --save_strategy steps --rlhf_type grpo
  --model "$MODEL_PATH" --torch_dtype bfloat16 --template qwen3_vl_v1
  --train_type full --freeze_vit "${FREEZE_VIT:-true}" --freeze_aligner "${FREEZE_ALIGNER:-true}"
  --custom_register_path dataset.time_select model/template/Qwen3-VL-v1.py
  --dataset "$TRAIN_DATASET" --dataset_num_proc 4 --dataloader_num_workers 4
  --load_from_cache_file false --split_dataset_ratio 0
  --max_length "${MAX_MODEL_LEN:-16384}" --max_completion_length "${MAX_COMPLETION_LENGTH:-768}" --soft_cache_length 1024
  --num_generations 8 --temperature 0.9 --top_p 0.9 --top_k 50
  --num_train_epochs "${TRAIN_EPOCHS:-1}"
  --per_device_train_batch_size 1 --gradient_accumulation_steps 2
  --gradient_checkpointing true --learning_rate 1e-6 --beta 0.04
  --seed 42 --data_seed 42 --warmup_ratio 0.05 --lr_scheduler_type cosine
  --optim adamw_torch_fused --weight_decay 0.1 --adam_beta1 0.9 --adam_beta2 0.95
  --adam_epsilon 1e-8 --max_grad_norm 1 --scale_rewards group
  --save_steps "${SAVE_STEPS:-200}" --save_total_limit 10 --save_only_model false
  --logging_steps 1 --log_completions true --log_entropy true --report_to none
  --output_dir "$RUN_DIR/checkpoints" --add_version false
  --external_plugins model/reward/select_iou.py model/plugin/tool_use_scheduler.py model/trainer/splitgrpotrainer.py
  --reward_funcs multi_turn_relevance_confidence multi_turn_relevance_and_answer_formating
  --multi_turn_scheduler "$SCHEDULER" --padding_side left --loss_scale last_round
  --use_vllm true --vllm_use_async_engine true --vllm_server_pass_dataset true
  --vllm_mode server --vllm_server_host 127.0.0.1 --vllm_server_port "$ROLLOUT_PORT"
  --vllm_server_timeout 240 --deepspeed "${DEEPSPEED:-zero3}")
exec swift "${ARGS[@]}"
