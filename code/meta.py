"""Dataset/model metadata used in the manuscript. usage: python meta.py RUNS_DIR RESULTS_DIR"""
import os
import sys
import json
import collections
sys.path.insert(0, os.path.dirname(__file__))
import data as D
import tags as T
import scoring as S
from train import DATA

RUNS, RES = sys.argv[1], sys.argv[2]
V = D.Vocab.load(f"{RUNS}/vocab.json")
sents = D.read_align(f"{DATA}/alignments/modeling/qalb14/qalb14_train.txt")
tt = [T.tags_from_alignment(s) for s in sents]
tr = tt[:-1000]
cnt = collections.Counter(t for _, tg in tr for t in tg)
tot = sum(cnt.values())
nonk = sum(c for t, c in cnt.items() if t != "K")
vt = set(V.tags)
cov = sum(c for t, c in cnt.items() if t != "K" and t in vt) / nonk
allc = collections.Counter(t for _, tg in tt for t in tg)
keep_all = allc["K"] / sum(allc.values())
log = json.load(open(f"{RUNS}/multiexit_L6_s1/train_log.json"))
m2 = D.read_m2(f"{DATA}/{D.EVAL_SETS['qalb14_test']}")
nbar = sum(len(x["src"]) for x in m2) / len(m2)
d, ff, L, nt = 256, 1024, 6, len(V.tags)
EMB = (21 * 2 + 22 * 3 + 23 * 4) * 64 * 32 + (192 + 192) * 256
shared = 4 * d * d + 2 * nbar * d
cfull = nbar * EMB + L * nbar * (shared + 2 * d * ff) + nbar * d * nt
rho = (nbar * EMB + L * nbar * shared + nbar * (2 * d * ff + d * nt)) / cfull
head_share = d * nt / (shared + 2 * d * ff)
emb_share = EMB / (EMB + L * (shared + 2 * d * ff) + d * nt)
# oracle F0.5 of the tag vocabulary on the dev set (official M2)
dev_al = D.read_align(f"{DATA}/alignments/modeling/qalb14/qalb14_dev.txt")
m2d = D.read_m2(f"{DATA}/{D.EVAL_SETS['qalb14_dev']}")
hyp = []
for a, m in zip(dev_al, m2d):
    toks, tg = T.tags_from_alignment(a)
    if toks != m["src"]:
        hyp.append(" ".join(m["src"]))
        continue
    hyp.append(T.apply_tags(toks, [t if t in vt else "K" for t in tg]))
op, orr, of = S.official_m2(hyp, f"{DATA}/{D.EVAL_SETS['qalb14_dev']}")
macros = {
    "NumTags": (nt, "{:d}"), "TagCoverage": (100 * cov, "{:.1f}"), "KeepShareTrain": (100 * keep_all, "{:.1f}"),
    "ErrTokShare": (100 * (1 - keep_all), "{:.1f}"), "TrainSents": (len(tr), "{:,}"),
    "TrainTokensK": (sum(len(x) for x, _ in tr) / 1000, "{:.0f}"), "NumWordsK": (len(V.words) / 1000, "{:.1f}"),
    "ParamsM": (log["params"] / 1e6, "{:.1f}"), "RhoMin": (rho, "{:.2f}"), "HeadShare": (100 * head_share, "{:.0f}"), "EmbShare": (100 * emb_share, "{:.0f}"), "EmbMACsK": (EMB / 1000, "{:.0f}"),
    "AlphaOC": (0.015, "{:.3f}"), "AlphaC": (0.03, "{:.2f}"), "PowerW": (5.0, "{:.0f}"), "OracleF": (100 * of, "{:.2f}"),
    "TrainMinutes": (log["train_time_s"] / 60, "{:.0f}"),
}
json.dump({"power_w": 5.0, "alpha_oc": 0.015, "alpha_c": 0.03, "macros": macros, "sweep": True}, open(f"{RES}/meta.json", "w"), indent=1)
print({k: v[1].format(v[0]) for k, v in macros.items()})
