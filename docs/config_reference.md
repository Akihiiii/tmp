# Config Reference

Important HiCA fields:

- `num_clusters`: output compressed token count. Main value: `128`.
- `assignment_tau`: cosine-soft assignment temperature. Main value: `0.2`.
- `center_method`: only `gmm` is supported in this clean release.
- `retrieval_tau`: temperature for in-batch retrieval cross entropy. Main value: `0.5`.
- `retrieval_score_normalization`: `none` for the main ViDoRe2 setting.
- `lambda_retrieval`, `lambda_hit`, `lambda_preserve`: loss weights. Main values: `0.5`, `0.15`, `0.2`.
- `hit_entropy_margin`: entropy margin for query-hit tokens. Main value: `0.2`.
- `lora_target_suffixes`: default `[q_proj, v_proj, o_proj]`.
