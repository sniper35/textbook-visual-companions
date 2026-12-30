#!/usr/bin/env python3
"""Section 5.2.2 measured: how long one inference-engine iteration takes on a GPU, as a function of how many
sequences are decoding (D) and how many prompt tokens are being prefilled (P) in the same iteration.

Runs on the box (one RTX 5080, about 3 minutes):
    uv run --no-project --with torch --with numpy python ch05b_gpu.py out.json

The model is a decoder with the shapes of Qwen2.5-0.5B (24 layers, width 896, 14 query heads and 2 key-value
heads of size 64, SwiGLU width 4864, vocabulary 151,936, tied embeddings), in float16 with random weights.
Timing does not depend on the values of the weights. Rotary embeddings are left out (elementwise, small).

One iteration is what a continuous-batching engine runs (Figs. 5.10, 5.11, 5.13): the D decoding tokens and the
P prefill tokens are concatenated into one (D + P, d) matrix for every linear layer; attention is computed per
group: each decoding token attends to its own KV cache of length `ctx`, the prefill chunk attends causally to
itself. Logits are computed for the D decoding rows and the last prefill row only.

Each configuration is captured as a CUDA graph (as vLLM and TensorRT-LLM do for decoding) and replayed;
the eager (no graph) time is also recorded for the decode-only sweep. Median of 30 replays after 5 warm-ups.
"""
import json
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

L, d, H, HKV, DH, FFN, V = 24, 896, 14, 2, 64, 4864, 151936
G = H // HKV
dev, dt = "cuda", torch.float16
torch.manual_seed(0)


def w(*shape):
    return torch.randn(*shape, device=dev, dtype=dt) * 0.02


layers = [dict(g1=torch.ones(d, device=dev, dtype=dt), wqkv=w(d, (H + 2 * HKV) * DH), wo=w(H * DH, d),
               g2=torch.ones(d, device=dev, dtype=dt), wgu=w(d, 2 * FFN), wd=w(FFN, d)) for _ in range(L)]
emb, gf = w(V, d), torch.ones(d, device=dev, dtype=dt)
N_PARAM = sum(t.numel() for lay in layers for t in lay.values()) + emb.numel() + gf.numel()


def rms(x, g):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * g


def make_iteration(D, P, ctx):
    """Static buffers and a function running one mixed iteration. Returns (fn, buffers)."""
    kc = [torch.randn(D, HKV, ctx + 1, DH, device=dev, dtype=dt) for _ in range(L)] if D else None
    vc = [torch.randn(D, HKV, ctx + 1, DH, device=dev, dtype=dt) for _ in range(L)] if D else None
    tok = torch.randint(0, V, (D + P,), device=dev)

    def fn():
        x = emb[tok]                                              # (D + P, d)
        for i, lay in enumerate(layers):
            h = rms(x, lay["g1"])
            qkv = h @ lay["wqkv"]
            q, k, v = qkv.split([H * DH, HKV * DH, HKV * DH], dim=-1)
            outs = []
            if D:                                                 # decode: one query per sequence, its own cache
                kc[i][:, :, ctx] = k[:D].view(D, HKV, DH)        # append this token's key and value
                vc[i][:, :, ctx] = v[:D].view(D, HKV, DH)
                qd = q[:D].view(D, HKV, G, DH)
                s = (qd @ kc[i].transpose(-1, -2)) * DH ** -0.5   # (D, HKV, G, ctx + 1)
                o = torch.softmax(s.float(), -1).to(dt) @ vc[i]   # (D, HKV, G, DH)
                outs.append(o.reshape(D, H * DH))
            if P:                                                 # prefill chunk: causal attention within it
                qp = q[D:].view(P, H, DH).transpose(0, 1)
                kp = k[D:].view(P, HKV, DH).transpose(0, 1).repeat_interleave(G, 0)
                vp = v[D:].view(P, HKV, DH).transpose(0, 1).repeat_interleave(G, 0)
                o = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True)
                outs.append(o.transpose(0, 1).reshape(P, H * DH))
            x = x + torch.cat(outs) @ lay["wo"]
            h = rms(x, lay["g2"])
            g, u = (h @ lay["wgu"]).chunk(2, dim=-1)
            x = x + (F.silu(g) * u) @ lay["wd"]
        sel = x[:D] if not P else torch.cat([x[:D], x[-1:]])
        return (rms(sel, gf) @ emb.T).argmax(-1)                  # next token for every row that needs one
    return fn, (kc, vc, tok)


def time_fn(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def measure(D, P, ctx, eager=False):
    fn, bufs = make_iteration(D, P, ctx)
    out = {"D": D, "P": P, "ctx": ctx}
    with torch.no_grad():
        if eager:
            out["eager_ms"] = time_fn(fn)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        out["ms"] = time_fn(g.replay)
    del g, fn, bufs
    torch.cuda.empty_cache()
    return out


def gpu_state():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except Exception as e:                                        # noqa: BLE001
        return str(e)


def main():
    t0 = time.time()
    res = {"model": "Qwen2.5-0.5B shapes, random weights, float16", "params": N_PARAM, "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "date": time.strftime("%Y-%m-%d"), "gpu_state_before": gpu_state()}
    print(res)
    res["decode"] = []
    for D in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        r = measure(D, 0, 512, eager=True)
        res["decode"].append(r)
        print(f"decode  D={D:4d} ctx=512   graph {r['ms']:7.3f} ms   eager {r['eager_ms']:7.3f} ms   {D / r['ms'] * 1000:9.0f} tok/s")
    res["decode_ctx"] = []
    for ctx in [128, 512, 1024, 2048, 4096]:
        r = measure(64, 0, ctx)
        res["decode_ctx"].append(r)
        print(f"decode  D=  64 ctx={ctx:4d}  graph {r['ms']:7.3f} ms")
    res["prefill"] = []
    for P in [16, 64, 128, 256, 512, 1024, 2048, 4096]:
        r = measure(0, P, 0)
        res["prefill"].append(r)
        print(f"prefill P={P:4d}             graph {r['ms']:7.3f} ms   {P / r['ms'] * 1000:9.0f} tok/s")
    res["mixed"] = []
    for P in [0, 128, 512, 2048]:
        for D in [0, 16, 64, 128]:
            if P == 0 and D == 0:
                continue
            r = measure(D, P, 512)
            res["mixed"].append(r)
            print(f"mixed   D={D:4d} P={P:4d} ctx=512   graph {r['ms']:7.3f} ms")
    res["gpu_state_after"] = gpu_state()
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print("done in", res["seconds"], "s")


if __name__ == "__main__":
    main()
