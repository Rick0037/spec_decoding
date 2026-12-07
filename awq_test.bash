cd /root/autodl-tmp/code/spec-decoding-main || exit 1
set -o pipefail

# 两次运行共用完全相同的环境，避免精度、后端或离线缓存配置不一致。
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:/root/autodl-tmp/code/LlmQT"
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# 每次基准测试重新记录，避免把历史结果追加到同一份日志后误作本次结果。
LOG_PATH=bench_awq_accept.log
: > "$LOG_PATH"

# 除 target 外，所有影响输入、生成和验证的参数必须保持一致。
COMMON_ARGS=(
  --eagle3-draft taobao-mnn/Qwen3-VL-8B-Instruct-Eagle3
  --tsv /root/autodl-tmp/LMUData/ChartQA_TEST.tsv
  --num-samples 10
  --max-new-tokens 130
  --verify-backend eager
  --explain
  --dtype float16
)

run_case() {
  local target_path=$1
  local draft_weights_path=${2:-}
  local svd_rank=${3:-0}
  local draft_args=()
  local svd_args=()
  if [[ -n "$draft_weights_path" ]]; then
    draft_args=(--draft-weights-path "$draft_weights_path")
  fi
  if [[ "$svd_rank" -gt 0 ]]; then
    svd_args=(--svd-rank "$svd_rank" --svd-candidates "${SVD_CANDIDATES:-128}")
  fi
  .venv/bin/python spec_decoding/eagle3_sgl/example/run_eagle3_sgl_qwen3vl_vl_awq.py \
    --target "$target_path" \
    "${COMMON_ARGS[@]}" \
    "${draft_args[@]}" \
    "${svd_args[@]}" \
    2>&1 | tee -a "$LOG_PATH"
}

# 即使其中一组 lossless 校验失败，也跑完其余组，最后统一返回非零状态。
status=0
run_case /root/autodl-tmp/models/Qwen3-VL-8B-Instruct || status=1
run_case /root/autodl-tmp/models/Qwen3-VL-8B-quant || status=1
run_case \
  /root/autodl-tmp/models/Qwen3-VL-8B-Instruct \
  /root/autodl-tmp/models/Qwen3-VL-8B-Instruct-Eagle3-AWQ-W4G128-fp16 || status=1
# lm_head SVD 低秩粗排 + 精确召回; 只替换 draft 子节点 head, 其余条件不变.
run_case /root/autodl-tmp/models/Qwen3-VL-8B-Instruct "" "${SVD_RANK:-512}" || status=1
# AWQ draft 与 SVD head 叠加.
run_case \
  /root/autodl-tmp/models/Qwen3-VL-8B-Instruct \
  /root/autodl-tmp/models/Qwen3-VL-8B-Instruct-Eagle3-AWQ-W4G128-fp16 \
  "${SVD_RANK:-512}" || status=1
exit "$status"