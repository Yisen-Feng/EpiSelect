#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" inference
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES=${GPU:-0}
ARGS=(deploy
  --model "$MODEL_PATH" --infer_backend vllm --served_model_name default
  --custom_register_path dataset.time_select model/template/Qwen3-VL-v1.py
  --template qwen3_vl_v1 --agent_template hermes
  --vllm_max_model_len "${MAX_MODEL_LEN:-32768}" --vllm_gpu_memory_utilization 0.8
  --vllm_mm_processor_cache_gb 0 --vllm_limit_mm_per_prompt '{"image":0,"video":5}'
  --result_path "$RUN_DIR/server.jsonl" --verbose false --port "$PORT")
exec swift "${ARGS[@]}"
