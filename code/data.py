"""Data loading for QALB-2014/2015 and ZAEBUC (CAMeL-Lab releases).

Training labels come from the CAMeL-Lab word alignments; evaluation inputs and
gold edits come from the official M2 files.
"""
import collections
import json
import os
import random
import torch
import tags as T

MAXC = 20


def read_align(p):
    sents, cur = [], []
    with open(p, encoding="utf8") as f:
        next(f)
        for l in f:
            l = l.rstrip("\n")
            if l == "":
                if cur:
                    sents.append(cur)
                    cur = []
                continue
            s, t = (l.split("\t") + [""])[:2]
            cur.append((s, t))
    if cur:
        sents.append(cur)
    return sents


def read_m2(p):
    out, cur = [], None
    with open(p, encoding="utf8") as f:
        for l in f:
            l = l.rstrip("\n")
            if l.startswith("S "):
                cur = {"src": l[2:].split(), "edits": []}
                out.append(cur)
            elif l.startswith("A ") and cur is not None:
                parts = l[2:].split("|||")
                s, e = map(int, parts[0].split())
                ann = int(parts[-1]) if parts[-1].strip().isdigit() else 0
                if ann == 0 and parts[1] not in ("noop",):
                    cur["edits"].append((s, e, parts[2]))
    return out


def gold_change_sets(m2sent):
    mod, ins = set(), set()
    for s, e, _ in m2sent["edits"]:
        if s == e:
            ins.add(s)
        else:
            mod.update(range(s, e))
    return mod, ins


class Vocab:
    def __init__(self, words, chars, tags):
        self.w = {w: i for i, w in enumerate(words)}
        self.c = {c: i for i, c in enumerate(chars)}
        self.t = {t: i for i, t in enumerate(tags)}
        self.words, self.chars, self.tags = words, chars, tags

    @classmethod
    def build(cls, sents_tok_tag, min_w=2, min_tag=5):
        wc, cc, tc = collections.Counter(), collections.Counter(), collections.Counter()
        for toks, tg in sents_tok_tag:
            wc.update(toks)
            tc.update(tg)
            for w in toks:
                cc.update(w[:MAXC])
        words = ["<pad>", "<unk>"] + [w for w, c in wc.most_common() if c >= min_w]
        chars = ["<pad>", "<unk>"] + [c for c, n in cc.most_common() if n >= 2]
        tags = ["K"] + [t for t, c in tc.most_common() if c >= min_tag and t != "K"]
        return cls(words, chars, tags)

    def save(self, p):
        json.dump({"words": self.words, "chars": self.chars, "tags": self.tags}, open(p, "w", encoding="utf8"), ensure_ascii=False)

    @classmethod
    def load(cls, p):
        d = json.load(open(p, encoding="utf8"))
        return cls(d["words"], d["chars"], d["tags"])

    def enc_tokens(self, toks):
        w = torch.tensor([self.w.get(x, 1) for x in toks], dtype=torch.long)
        c = torch.zeros(len(toks), MAXC, dtype=torch.long)
        for i, x in enumerate(toks):
            ids = [self.c.get(ch, 1) for ch in x[:MAXC]] or [1]
            c[i, : len(ids)] = torch.tensor(ids)
        return w, c

    def enc_tags(self, tg):
        return torch.tensor([self.t.get(x, 0) for x in tg], dtype=torch.long)


def chunk(toks, tg, maxlen=128):
    out, i = [], 0
    while i < len(toks):
        j = min(len(toks), i + maxlen)
        while j < len(toks) and j > i + 1 and tg[j] == T.MERGE:
            j -= 1
        out.append((toks[i:j], tg[i:j]))
        i = j
    return out


def make_batches(items, max_tokens=3000, shuffle=True, seed=0):
    """items: list of (w, c, t). Length-bucketed batches."""
    idx = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    batches, cur, curmax = [], [], 0
    for i in idx:
        L = len(items[i][0])
        if cur and max(curmax, L) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, curmax = [], 0
        cur.append(i)
        curmax = max(curmax, L)
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches


def collate(items, ids):
    B = len(ids)
    T_ = max(len(items[i][0]) for i in ids)
    W = torch.zeros(B, T_, dtype=torch.long)
    C = torch.zeros(B, T_, MAXC, dtype=torch.long)
    Y = torch.full((B, T_), -100, dtype=torch.long)
    M = torch.ones(B, T_, dtype=torch.bool)
    for b, i in enumerate(ids):
        w, c, t = items[i]
        n = len(w)
        W[b, :n], C[b, :n], Y[b, :n], M[b, :n] = w, c, t, False
    return W, C, Y, M


EVAL_SETS = {
    "qalb14_dev": "qalb/2014/dev/QALB-2014-L1-Dev.m2",
    "qalb14_test": "qalb/2014/test/QALB-2014-L1-Test.m2",
    "qalb15_l1_test": "qalb/2015/test/QALB-2015-L1-Test.m2",
    "qalb15_l2_test": "qalb/2015/test/QALB-2015-L2-Test.m2",
    "zaebuc_test": "m2edits/zaebuc/zaebuc_test.m2",
}
