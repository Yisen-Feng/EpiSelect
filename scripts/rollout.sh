#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" train
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES=${ROLLOUT_GPU:-4}
ARGS=(rollout --vllm_enforce_eager true --model "$MODEL_PATH" --torch_dtype bfloat16 --template qwen3_vl_v1
  --custom_register_path dataset.time_select model/template/Qwen3-VL-v1.py
  --external_plugins model/plugin/tool_use_scheduler.py
  --multi_turn_scheduler "$SCHEDULER" --vllm_use_async_engine true
  --vllm_tensor_parallel_size 1 --vllm_data_parallel_size 1
  --vllm_gpu_memory_utilization 0.8 --vllm_max_model_len "${MAX_MODEL_LEN:-32768}"
  --vllm_max_num_seqs "${ROLLOUT_MAX_SEQS:-2}"
  --vllm_limit_mm_per_prompt '{"image":0,"video":5}' --vllm_mm_processor_cache_gb 0
  --vllm_engine_kwargs '{"max_num_batched_tokens":8192,"enable_chunked_prefill":true}'
  --result_path "$RUN_DIR/rollout.jsonl" --host 127.0.0.1 --port "$ROLLOUT_PORT")
exec swift "${ARGS[@]}"
