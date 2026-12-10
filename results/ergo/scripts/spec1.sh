bash /data/fit.sh spec1 --kv-cache-memory 590558003 --kv-cache-dtype fp8 --max-num-batched-tokens 512 --max-num-seqs 32 \
  --compilation-config "{\"cudagraph_capture_sizes\": [1, 2, 4, 8, 16, 32]}" \
  --kernel-config "{\"enable_flashinfer_autotune\": false, \"moe_backend\": \"marlin\"}" \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"Amazon-FMR/Ergo-dspark\",\"num_speculative_tokens\":8,\"attention_backend\":\"FLASH_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"}" \
  --draft-kv-pool
