# Implementation Details

Core files:

- `colpali_engine/compression/token_pooling/qas_gcc_token_pooling.py`: training compressor, hit attribution, hit entropy loss.
- `colpali_engine/compression/token_pooling/gmm_cosine_soft_token_pooling.py`: inference-time GMM-cosine-soft compressor.
- `colpali_engine/trainer/qas_gcc_torch_training.py`: cache/replay trainer and loss computation.
- `hica/retrievers/colqwen_gmm_retriever.py`: compressed ColQwen retriever for evaluation.

The GMM center fit and hard assignment are detached from gradient. The selected soft confidence and entropy remain differentiable with respect to the page embeddings. This makes the method end-to-end trainable through the encoder/LoRA replay path, but not fully differentiable through the discrete clustering operation.
