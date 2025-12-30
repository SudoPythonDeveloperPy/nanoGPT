import torch
import torch.nn as nn
import math

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, n_embd=128, n_layer=2, n_head=2, block_size=64):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, n_embd))
        self.blocks = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=n_embd, nhead=n_head)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        b, t = idx.size()
        tok = self.token_emb(idx)                  # token embeddings
        pos = self.pos_emb[:, :t, :]               # positional
        x = tok + pos
        for block in self.blocks:
            x = block(x, x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits