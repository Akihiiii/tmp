# METHOD: HiCA GMM-Cosine-Soft Compression Training

HiCA compresses each page from dense visual tokens `X = [x_1, ..., x_N]` to a fixed set of representative tokens `Z = [z_1, ..., z_K]`, with `K=128` in the main configuration. Retrieval continues to use ColPali-style late interaction over compressed document tokens.

## Compression

For each page independently, HiCA fits `K_eff = min(K, N)` GMM centers on detached page embeddings. The fitted centers are not learnable model parameters.

For token `x_i` and center `c_k`, the assignment distribution is:

```text
P_ik = softmax_k(cos(x_i, c_k) / tau_assign)
```

The main setting uses `tau_assign = 0.2`. Hard routing is selected by `h_i = argmax_k P_ik`, and token confidence is `p_i = max_k P_ik`. Cluster representatives are pmax-weighted means:

```text
z_k = normalize(sum_{i:h_i=k} p_i x_i / sum_{i:h_i=k} p_i)
```

The hard argmax is detached. This is not a straight-through estimator. Gradients pass through the selected soft confidence `p_i`, assignment entropy, and source embeddings under fixed routing, but not through the discrete routing decision or the GMM fitting procedure.

## Training Objective

For a batch of `B` positive query-page pairs `(Q_i, Z_i)`, the retrieval loss is one-way in-batch cross entropy:

```text
L_ret = -1/B sum_i log exp(S(Q_i, Z_i) / tau_ret) / sum_j exp(S(Q_i, Z_j) / tau_ret)
```

where `S` is MaxSim over compressed document tokens. The main setting uses `tau_ret = 0.5` and no query-length normalization during ViDoRe2 evaluation.

The hit loss identifies query-hit page tokens using argmax over full uncompressed query-page token similarities. It penalizes high normalized assignment entropy on hit tokens:

```text
L_hit = mean_hit ReLU(H_norm(x_i) - margin)^2
```

The main setting uses `margin = 0.2`. A preserve loss aligns compressed-score behavior with a detached teacher score distribution using bidirectional KL.

The default total loss is:

```text
L = 0.5 L_ret + 0.15 L_hit + 0.2 L_preserve
```

## Default Main Configuration

- Backbone: ColQwen3
- Visual token budget before compression: 1280
- Compressed tokens: 128
- Center method: GMM
- Assignment temperature: 0.2
- Aggregation: pmax-weighted hard clusters
- LoRA: r=16, alpha=32, dropout=0.05, targets q_proj/v_proj/o_proj
- Optimizer LR: 1e-6
- Global batch size: 128
