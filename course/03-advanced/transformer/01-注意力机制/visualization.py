try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
import torch
import math


def visualize_attention_matrix(attn, title="注意力矩阵", save_path=None):
    fig, axes = plt.subplots(1, attn.size(0), figsize=(4 * attn.size(0), 4))
    if attn.size(0) == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        im = ax.imshow(attn[i].cpu().numpy(), cmap='viridis', aspect='auto')
        ax.set_title(f"Head {i}")
        ax.set_xlabel("Key 位置")
        ax.set_ylabel("Query 位置")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"注意力矩阵已保存: {save_path}")
    else:
        plt.savefig('attention_matrix.png', dpi=100, bbox_inches='tight')
        print("注意力矩阵已保存: attention_matrix.png")
    plt.close()


def visualize_positional_encoding(pe, d_model, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    pe_np = pe[0, :20].numpy()
    im = ax.imshow(pe_np, cmap='RdBu_r', aspect='auto')
    ax.set_title("正弦位置编码 (前20个位置)")
    ax.set_xlabel("维度")
    ax.set_ylabel("位置")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"位置编码可视化已保存: {save_path}")
    else:
        plt.savefig('positional_encoding.png', dpi=100, bbox_inches='tight')
        print("位置编码可视化已保存: positional_encoding.png")
    plt.close()


if __name__ == "__main__":
    print("=== 注意力可视化演示 ===")
    from multi_head import MultiHeadAttention, PositionalEncoding

    d_model, num_heads = 8, 2
    B, N = 1, 4
    x = torch.randn(B, N, d_model)
    mha = MultiHeadAttention(d_model, num_heads)
    _, attn = mha(x)
    visualize_attention_matrix(attn[0], title="多头注意力权重",
                               save_path="attention_matrix.png")

    print("\n=== 位置编码可视化 ===")
    pe_layer = PositionalEncoding(d_model=16, max_len=100)
    visualize_positional_encoding(pe_layer.pe, d_model=16,
                                   save_path="positional_encoding.png")