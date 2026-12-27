"""Edit extraction, fast edit-level P/R/F0.5, over-correction, and a wrapper
around the official M2 scorer (Python-3 port of the QALB/NUS scorer)."""
import os
import subprocess
import tempfile
import tags as T


def pred_edits(tokens, tg):
    """Edits implied by tags: set of (start, end, correction)."""
    ed = set()
    n = len(tokens)
    i = 0
    while i < n:
        sc, app = T.split_tag(tg[i])
        j = i + 1
        apps = [app] if app else []
        while j < n and T.split_tag(tg[j])[0] == T.MERGE:
            a2 = T.split_tag(tg[j])[1]
            if a2:
                apps.append(a2)
            j += 1
        if sc not in (T.KEEP, T.MERGE):
            span = " ".join(tokens[i:j])
            res = T.apply_script(span, sc)
            if res is not None and res != span:
                ed.add((i, j, res))
        for a in apps:
            ed.add((j, j, a))
        i = j
    return ed


def gold_edits(m2s):
    return {(s, e, c) for s, e, c in m2s["edits"]}


def sentence_counts(tokens, tg, m2s):
    """Return dict with tp, fp, fn, false_edits, n_tok, gold_keep."""
    pe, ge = pred_edits(tokens, tg), gold_edits(m2s)
    tp = len(pe & ge)
    gmod, gins = set(), set()
    for s, e, _ in ge:
        if s == e:
            gins.add(s)
        else:
            gmod.update(range(s, e))
    pmod, pins = T.changed_positions(tokens, tg)
    fe = len(pmod - gmod) + len(pins - gins)
    n = len(tokens)
    return {"tp": tp, "fp": len(pe) - tp, "fn": len(ge) - tp, "fe": fe,
            "n": n, "gkeep": n - len(gmod), "npred": len(pe)}


def prf(tp, fp, fn, beta=0.5):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0
    return p, r, f


M2 = os.environ.get("M2SCORER", os.path.expanduser("~/m2py3/m2scorer.py"))


_CACHE = os.environ.get("M2CACHE")


def official_m2(hyp_lines, m2_path):
    """Official M2 P/R/F0.5; results cached on disk by hash of (hypotheses, gold file)."""
    import hashlib
    import json
    key = hashlib.sha256(("\n".join(hyp_lines) + "||" + os.path.basename(m2_path)).encode("utf8")).hexdigest()
    if _CACHE:
        os.makedirs(_CACHE, exist_ok=True)
        cp = os.path.join(_CACHE, key + ".json")
        if os.path.exists(cp):
            return tuple(json.load(open(cp)))
    res = _official_m2(hyp_lines, m2_path)
    if _CACHE and None not in res:
        json.dump(list(res), open(cp, "w"))
    return res


def _official_m2(hyp_lines, m2_path):
    with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf8", suffix=".txt") as f:
        f.write("\n".join(hyp_lines) + "\n")
        hp = f.name
    env = dict(os.environ)
    env.pop("PYTHONSAFEPATH", None)
    env["PYTHONPATH"] = os.path.dirname(M2)
    out = subprocess.run(["python3", M2, hp, m2_path], capture_output=True, text=True, env=env).stdout
    os.unlink(hp)
    vals = {}
    for l in out.splitlines():
        if ":" in l:
            k, v = l.split(":", 1)
            vals[k.strip()] = float(v)
    return vals.get("Precision"), vals.get("Recall"), vals.get("F_0.5")
