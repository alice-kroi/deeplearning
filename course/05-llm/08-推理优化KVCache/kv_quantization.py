import torch


def quantize_kv_cache(k_cache: torch.Tensor, v_cache: torch.Tensor, bits: int = 8):
    qmax = (1 << (bits - 1)) - 1
    k_abs_max = k_cache.abs().amax()
    v_abs_max = v_cache.abs().amax()
    k_scale = k_abs_max / qmax if k_abs_max > 0 else torch.tensor(1.0)
    v_scale = v_abs_max / qmax if v_abs_max > 0 else torch.tensor(1.0)
    k_q = (k_cache / k_scale).clamp(-qmax, qmax).round().to(torch.int8)
    v_q = (v_cache / v_scale).clamp(-qmax, qmax).round().to(torch.int8)
    return k_q, v_q, k_scale, v_scale


def dequantize_kv(k_q: torch.Tensor, v_q: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor):
    return k_q.float() * k_scale, v_q.float() * v_scale


def run_kv_quantization():
    print("=" * 60)
    print("KV Cache 量化演示")
    print("=" * 60)

    torch.manual_seed(42)
    k = torch.randn(2, 4, 32, 64) * 0.5
    v = torch.randn(2, 4, 32, 64) * 0.5

    k_q, v_q, k_s, v_s = quantize_kv_cache(k, v, 8)
    k_deq, v_deq = dequantize_kv(k_q, v_q, k_s, v_s)

    k_err = (k - k_deq).abs().max().item()
    v_err = (v - v_deq).abs().max().item()
    print(f"K 量化误差: {k_err:.6f}")
    print(f"V 量化误差: {v_err:.6f}")
    print(f"压缩比: 4x (fp32→int8)")

    for bits in [8, 4]:
        kq, vq, ks, vs = quantize_kv_cache(k, v, bits)
        ke, ve = dequantize_kv(kq, vq, ks, vs)
        print(f"  {bits}-bit: K误差={(k-ke).abs().max():.6f}, V误差={(v-ve).abs().max():.6f}")

    print("\nKV Cache 量化: 显存节省 4x，精度损失小")


if __name__ == "__main__":
    run_kv_quantization()