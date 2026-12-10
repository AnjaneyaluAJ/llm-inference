bash /data/fit.sh spec3 --kv-cache-memory 268435456 --kv-cache-dtype fp8 --max-num-batched-tokens 512 --max-num-seqs 8 --max-model-len 32768 \
  --compilation-config "{\"cudagraph_capture_sizes\": [1, 2, 4, 8], \"inductor_compile_config\": {\"max_autotune\": false, \"coordinate_descent_tuning\": false}}" \
  --kernel-config "{\"enable_flashinfer_autotune\": false, \"moe_backend\": \"marlin\"}" \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"Amazon-FMR/Ergo-dspark\",\"num_speculative_tokens\":8,\"attention_backend\":\"FLASH_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"}" \
  --draft-kv-pool
