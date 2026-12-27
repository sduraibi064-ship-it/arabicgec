"""Multi-exit Transformer edit tagger with token-level early exit.

The encoder is pre-LayerNorm. At inference, `early_exit_forward` skips the
query projection, attention output and feed-forward block of every token that
has already exited; exited tokens keep their frozen hidden state, which still
serves as key/value for the remaining tokens (Li et al., ACL 2021 style).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharCNN(nn.Module):
    def __init__(self, n_chars, emb=32, filters=64, widths=(2, 3, 4)):
        super().__init__()
        self.emb = nn.Embedding(n_chars, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, w, padding=w - 1) for w in widths])
        self.out_dim = filters * len(widths)

    def forward(self, chars):  # chars: (N, W) char ids per token
        x = self.emb(chars).transpose(1, 2)
        hs = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return torch.cat(hs, dim=1)


def sinusoid(n, d):
    pos = torch.arange(n).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Layer(nn.Module):
    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.h, self.dk = h, d // h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.f1, self.f2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.drop = nn.Dropout(drop)

    def attn(self, xq, xkv, mask):
        # xq: (B,Tq,d) xkv: (B,T,d) mask: (B,T) True = pad
        B, Tq, d = xq.shape
        T = xkv.shape[1]
        q = self.q(xq).view(B, Tq, self.h, self.dk).transpose(1, 2)
        k = self.k(xkv).view(B, T, self.h, self.dk).transpose(1, 2)
        v = self.v(xkv).view(B, T, self.h, self.dk).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        if mask is not None:
            s = s.masked_fill(mask[:, None, None, :], float("-inf"))
        a = self.drop(torch.softmax(s, dim=-1))
        return self.o((a @ v).transpose(1, 2).reshape(B, Tq, d))

    def forward(self, x, mask):
        y = self.ln1(x)
        x = x + self.drop(self.attn(y, y, mask))
        x = x + self.drop(self.f2(self.drop(torch.relu(self.f1(self.ln2(x))))))
        return x


class Encoder(nn.Module):
    """kind: 'multiexit' (L layers, one head per layer), 'single' (L layers,
    final head), 'hybrid' (L transformer layers + BiGRU + gated fusion)."""

    def __init__(self, n_words, n_chars, n_tags, d=256, L=6, h=4, ff=1024,
                 drop=0.1, kind="multiexit"):
        super().__init__()
        self.kind, self.L, self.d = kind, L, d
        self.wemb = nn.Embedding(n_words, 192, padding_idx=0)
        self.cnn = CharCNN(n_chars)
        self.proj = nn.Linear(192 + self.cnn.out_dim, d)
        self.register_buffer("pe", sinusoid(2048, d), persistent=False)
        self.layers = nn.ModuleList([Layer(d, h, ff, drop) for _ in range(L)])
        self.drop = nn.Dropout(drop)
        if kind == "multiexit":
            self.heads = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_tags)) for _ in range(L)])
        else:
            self.heads = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_tags))])
        if kind == "hybrid":
            self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
            self.gate = nn.Linear(2 * d, d)
        # per-exit temperature (fitted post hoc, not trained)
        self.register_buffer("temp", torch.ones(len(self.heads)))

    def embed(self, words, chars):
        B, T = words.shape
        c = self.cnn(chars.view(B * T, -1)).view(B, T, -1)
        x = self.proj(torch.cat([self.wemb(words), c], -1))
        return self.drop(x + self.pe[:T])

    def forward(self, words, chars, mask):
        """Training/full forward: returns list of logits (one per head)."""
        x = self.embed(words, chars)
        outs = []
        for i, lay in enumerate(self.layers):
            x = lay(x, mask)
            if self.kind == "multiexit":
                outs.append(self.heads[i](x))
        if self.kind == "single":
            outs.append(self.heads[0](x))
        elif self.kind == "hybrid":
            lens = (~mask).sum(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
            g, _ = self.gru(packed)
            g, _ = nn.utils.rnn.pad_packed_sequence(g, batch_first=True, total_length=x.shape[1])
            z = torch.sigmoid(self.gate(torch.cat([x, g], -1)))
            outs.append(self.heads[0](z * x + (1 - z) * g))
        return outs

    @torch.no_grad()
    def early_exit_forward(self, words, chars, policy):
        """Single sentence (B=1); thin wrapper around early_exit_batch.
        Returns final probs (T, n_tags), exit layer (T,), executed token-layers."""
        mask = torch.zeros_like(words, dtype=torch.bool)
        final, exit_layer, work = self.early_exit_batch(words, chars, mask, policy)
        return final[0], exit_layer[0], work

    @torch.no_grad()
    def early_exit_batch(self, words, chars, mask, policy):
        """Batched token-level early exit, eval mode.
        words/chars: (B,T[,C]); mask: (B,T) True = padding.
        Every layer computes layer norm, Q/K/V/O projections and attention for all
        tokens (so exited tokens keep serving as keys/values with their frozen
        state); the residual update, the feed-forward block and the exit head run
        only for active tokens, gathered into one flat matrix.
        policy(layer, probs, active_flat_idx) -> bool exit mask, or None for plain
        full-depth inference (only the last head runs)."""
        assert self.kind == "multiexit"
        B, T = words.shape
        x = self.embed(words, chars)  # (B,T,d)
        d = x.shape[-1]
        nt = self.heads[0][1].out_features
        flat_valid = (~mask).reshape(-1).nonzero().squeeze(1)
        active = flat_valid.clone()
        final = torch.zeros(B * T, nt)
        exit_layer = torch.full((B * T,), self.L - 1, dtype=torch.long)
        work = 0
        key_mask = mask if mask.any() else None
        for i, lay in enumerate(self.layers):
            if active.numel() == 0:
                break
            work += active.numel()
            y = lay.ln1(x)
            att = lay.attn(y, y, key_mask).reshape(B * T, d)
            xf = x.view(B * T, d)  # in-place update of active rows (no copy of the full state)
            xa = xf.index_select(0, active) + att.index_select(0, active)
            xa = xa + lay.f2(torch.relu(lay.f1(lay.ln2(xa))))
            xf.index_copy_(0, active, xa)
            if policy is None and i < self.L - 1:
                continue
            p = torch.softmax(self.heads[i](xa) / self.temp[i], -1)
            if i == self.L - 1:
                ex = torch.ones(active.numel(), dtype=torch.bool)
            else:
                ex = policy(i, p, active)
            idx = active[ex]
            final[idx] = p[ex]
            exit_layer[idx] = i
            active = active[~ex]
        return final.view(B, T, nt), exit_layer.view(B, T), work

    @torch.no_grad()
    def all_exit_probs(self, words, chars):
        """Full-depth forward (B=1) returning calibrated probs at every exit."""
        x = self.embed(words, chars)
        outs = []
        for i, lay in enumerate(self.layers):
            x = lay(x, None)
            if self.kind == "multiexit":
                outs.append(torch.softmax(self.heads[i](x)[0] / self.temp[i], -1))
        if self.kind != "multiexit":
            o = self.forward(words, chars, torch.zeros_like(words, dtype=torch.bool))[-1]
            outs.append(torch.softmax(o[0] / self.temp[0], -1))
        return outs
