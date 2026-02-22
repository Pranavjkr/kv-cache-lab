
## `src/kv_cache_demo.py`
```python
import argparse
import math
import time
import torch

def mha_step(q, k, v, heads: int):
    # q: [B, 1, D], k/v: [B, T, D]
    B, tq, D = q.shape
    T = k.shape[1]
    dh = D // heads

    q = q.view(B, tq, heads, dh).transpose(1, 2)  # [B, H, 1, dh]
    k = k.view(B, T, heads, dh).transpose(1, 2)   # [B, H, T, dh]
    v = v.view(B, T, heads, dh).transpose(1, 2)   # [B, H, T, dh]

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)  # [B,H,1,T]
    attn = torch.softmax(scores, dim=-1)
    out = attn @ v  # [B,H,1,dh]
    out = out.transpose(1, 2).contiguous().view(B, 1, D)  # [B,1,D]
    return out

@torch.no_grad()
def run_full_recompute(x, heads: int):
    # x: [B, T, D]
    B, T, D = x.shape
    outs = []
    for t in range(T):
        q = x[:, t:t+1, :]
        k = x[:, :t+1, :]
        v = x[:, :t+1, :]
        outs.append(mha_step(q, k, v, heads))
    return torch.cat(outs, dim=1)

@torch.no_grad()
def run_kv_cache(x, heads: int):
    B, T, D = x.shape
    k_cache = []
    v_cache = []
    outs = []
    for t in range(T):
        token = x[:, t:t+1, :]  # pretend this is the new token embedding
        k_cache.append(token)
        v_cache.append(token)
        k = torch.cat(k_cache, dim=1)
        v = torch.cat(v_cache, dim=1)
        outs.append(mha_step(token, k, v, heads))
    return torch.cat(outs, dim=1)

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--batch", type=int, default=1)
    args = p.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    x = torch.randn(args.batch, args.seq, args.d_model, device=device)

    # Warmup
    _ = run_full_recompute(x[:, :32, :], args.heads)
    _ = run_kv_cache(x[:, :32, :], args.heads)
    sync(device)

    t0 = time.perf_counter()
    _ = run_full_recompute(x, args.heads)
    sync(device)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    _ = run_kv_cache(x, args.heads)
    sync(device)
    t3 = time.perf_counter()

    # Cache size estimate (K+V): 2 * B * T * D * bytes_per_float
    bytes_per = 4  # float32
    cache_bytes = 2 * args.batch * args.seq * args.d_model * bytes_per

    print(f"Device: {device}")
    print(f"seq={args.seq}, d_model={args.d_model}, heads={args.heads}, batch={args.batch}")
    print(f"Full recompute: {(t1 - t0)*1e3:.2f} ms")
    print(f"KV cache mode : {(t3 - t2)*1e3:.2f} ms (toy demo; still concatenates)")
    print(f"KV cache size (approx): {cache_bytes/1e6:.2f} MB")

if __name__ == "__main__":
    main()