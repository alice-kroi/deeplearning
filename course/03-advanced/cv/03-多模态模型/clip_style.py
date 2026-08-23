import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleImageEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(32, out_dim)

    def forward(self, x):
        x = self.cnn(x).flatten(1)
        return self.proj(x)


class SimpleTextEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, out_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.proj = nn.Linear(embed_dim, out_dim)

    def forward(self, token_ids):
        x = self.emb(token_ids).mean(dim=1)
        return self.proj(x)


class SimpleCLIP(nn.Module):
    def __init__(self, vocab_size, embed_dim, out_dim):
        super().__init__()
        self.image_encoder = SimpleImageEncoder(out_dim)
        self.text_encoder = SimpleTextEncoder(vocab_size, embed_dim, out_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * 0.07)

    def forward(self, images, token_ids):
        v = self.image_encoder(images)
        t = self.text_encoder(token_ids)
        v = F.normalize(v, dim=-1)
        t = F.normalize(t, dim=-1)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * v @ t.t()
        return logits


if __name__ == "__main__":
    print("=== CLIP 风格双塔编码器演示 ===")
    vocab_size, embed_dim, out_dim = 32, 16, 32
    model = SimpleCLIP(vocab_size, embed_dim, out_dim)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    images = torch.randn(4, 1, 16, 16)
    tokens = torch.randint(1, vocab_size, (4, 10))
    logits = model(images, tokens)
    print(f"图像: {list(images.shape)}, 文本: {list(tokens.shape)}")
    print(f"相似度矩阵: {list(logits.shape)}")
    print(f"对角线应为最大: {[f'{logits[i, i]:.3f}' for i in range(4)]}")