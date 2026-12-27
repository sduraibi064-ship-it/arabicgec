"""Train an edit tagger.  usage: python train.py KIND LAYERS SEED OUTDIR [EPOCHS]
KIND in {multiexit, single, hybrid}."""
import os
import sys
import time
import json
import random
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
import data as D
import tags as T
from model import Encoder

DATA = os.environ.get("GEC_DATA", os.path.expanduser("~/gec_data"))


def load_train(vocab_path):
    sents = D.read_align(f"{DATA}/alignments/modeling/qalb14/qalb14_train.txt")
    tt = [T.tags_from_alignment(s) for s in sents]
    hold = tt[-1000:]  # held-out for epoch selection and temperature fitting
    tr = tt[:-1000]
    if os.path.exists(vocab_path):
        V = D.Vocab.load(vocab_path)
    else:
        V = D.Vocab.build(tr)
        V.save(vocab_path)
    def enc(lst):
        items = []
        for toks, tg in lst:
            for ct, cg in D.chunk(toks, tg):
                w, c = V.enc_tokens(ct)
                items.append((w, c, V.enc_tags(cg)))
        return items
    return V, enc(tr), enc(hold)


def evaluate_loss(model, items, L_heads):
    model.eval()
    tot, n = torch.zeros(L_heads), 0
    with torch.no_grad():
        for b in D.make_batches(items, 6000, shuffle=False):
            W, C, Y, M = D.collate(items, b)
            outs = model(W, C, M)
            for i, o in enumerate(outs):
                tot[i] += F.cross_entropy(o.reshape(-1, o.shape[-1]), Y.reshape(-1), reduction="sum")
            n += (Y != -100).sum().item()
    model.train()
    return (tot / n).tolist()


def main():
    kind, L, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
    random.seed(seed)
    torch.manual_seed(seed)
    V, tr, hold = load_train(os.path.join(os.path.dirname(out.rstrip("/")), "vocab.json"))
    model = Encoder(len(V.words), len(V.chars), len(V.tags), L=L, kind=kind)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    batches0 = D.make_batches(tr, 3000, shuffle=False)
    total = epochs * len(batches0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * max(0.05, 1 - s / total))
    log, best, step = [], 1e9, 0
    t0 = time.time()
    for ep in range(epochs):
        for b in D.make_batches(tr, 3000, shuffle=True, seed=seed * 100 + ep):
            W, C, Y, M = D.collate(tr, b)
            outs = model(W, C, M)
            loss = sum(F.cross_entropy(o.reshape(-1, o.shape[-1]), Y.reshape(-1)) for o in outs) / len(outs)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{total} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
        hl = evaluate_loss(model, hold, len(model.heads))
        log.append({"epoch": ep, "hold_loss": hl, "time_s": time.time() - t0})
        print(log[-1], flush=True)
        if hl[-1] < best:
            best = hl[-1]
            torch.save(model.state_dict(), f"{out}/model.pt")
    json.dump({"kind": kind, "L": L, "seed": seed, "epochs": epochs, "log": log,
               "params": sum(p.numel() for p in model.parameters()),
               "train_time_s": time.time() - t0}, open(f"{out}/train_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
