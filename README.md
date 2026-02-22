# KV Cache Lab

Minimal, educational experiments around Transformer attention **KV caching** and incremental decoding.

## Why this matters
In autoregressive LLM inference, recomputing attention keys/values each token is wasteful.
KV cache reuses past K/V to reduce compute (but increases memory pressure).

## Run
```bash
pip install -r requirements.txt
python src/kv_cache_demo.py --device cuda --seq 256 --d_model 512 --heads 8