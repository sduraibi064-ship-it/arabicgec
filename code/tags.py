"""Character-level edit-tag codec for Arabic GEC (sequence tagging).

Each source token receives one tag:
  K            keep the token unchanged
  M            token is merged into the preceding span (its text is consumed
               by the script of the first token of the span)
  <script>     character edit script applied to the token (or merged span)
  ...|A:<txt>  optional suffix: insert <txt> after the token (punctuation,
               missing words)
A script is a ';'-joined list of ops  OP POS LEN : TEXT  where OP in {R,D,I},
POS is 'b<i>' (offset from span start) or 'e<i>' (offset from span end).
"""
import difflib

KEEP = "K"
MERGE = "M"
DELW = "DEL"


def _pos(i, n):
    return f"b{i}" if i <= n - i else f"e{n - i}"


def _unpos(p, n):
    return int(p[1:]) if p[0] == "b" else n - int(p[1:])


def make_script(src, tgt):
    if src == tgt:
        return KEEP
    if tgt == "":
        return DELW
    n = len(src)
    ops = []
    sm = difflib.SequenceMatcher(None, src, tgt, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        code = {"replace": "R", "delete": "D", "insert": "I"}[op]
        ops.append(f"{code}{_pos(i1, n)}.{i2 - i1}:{tgt[j1:j2]}")
    return ";".join(ops)


def apply_script(src, script):
    """Apply a script; return None if it cannot be applied to src."""
    if script == KEEP:
        return src
    if script == DELW:
        return ""
    n = len(src)
    parsed = []
    for op in script.split(";"):
        head, txt = op.split(":", 1)
        code = head[0]
        p, ln = head[1:].split(".")
        i = _unpos(p, n)
        ln = int(ln)
        if i < 0 or i + ln > n:
            return None
        parsed.append((i, ln, code, txt))
    out = src
    for i, ln, code, txt in sorted(parsed, key=lambda x: -x[0]):
        if code == "I":
            out = out[:i] + txt + out[i:]
        else:
            out = out[:i] + txt + out[i + ln:]
    return out


def split_tag(tag):
    if "|A:" in tag:
        s, a = tag.split("|A:", 1)
        return s, a
    return tag, ""


def tags_from_alignment(pairs):
    """pairs: list of (source_span, target_span) from CAMeL alignments.
    Returns (tokens, tags)."""
    toks, tags = [], []
    pending_prefix = ""
    for s, t in pairs:
        if s == "":
            if toks:
                sc, a = split_tag(tags[-1])
                a = (a + " " + t).strip()
                tags[-1] = sc + "|A:" + a
            else:
                pending_prefix = (pending_prefix + " " + t).strip()
            continue
        words = s.split(" ")
        sc = make_script(s, t)
        toks.extend(words)
        tags.append(sc)
        tags.extend([MERGE] * (len(words) - 1))
    if pending_prefix and toks:  # rare: insertion before first token
        first = tags[0]
        sc, a = split_tag(first)
        if sc == KEEP:
            tags[0] = make_script(toks[0], pending_prefix + " " + toks[0]) + (("|A:" + a) if a else "")
    return toks, tags


def apply_tags(tokens, tags):
    """Reconstruct the corrected token string from per-token tags."""
    out = []
    i = 0
    n = len(tokens)
    while i < n:
        tag = tags[i]
        sc, app = split_tag(tag)
        if sc == MERGE:  # orphan merge: treat as keep
            sc = KEEP
        j = i + 1
        span_tags_app = []
        while j < n and split_tag(tags[j])[0] == MERGE:
            a2 = split_tag(tags[j])[1]
            if a2:
                span_tags_app.append(a2)
            j += 1
        span = " ".join(tokens[i:j])
        res = apply_script(span, sc)
        if res is None:
            res = span
        if res:
            out.append(res)
        for a in [app] + span_tags_app:
            if a:
                out.append(a)
        i = j
    return " ".join(" ".join(out).split())


def changed_positions(tokens, tags):
    """Return (set of modified token indices, set of insertion slots) implied
    by a tag sequence. Slot k means 'before token k' (k=len => end)."""
    mod, ins = set(), set()
    n = len(tokens)
    i = 0
    while i < n:
        sc, app = split_tag(tags[i])
        j = i + 1
        fol_app = False
        while j < n and split_tag(tags[j])[0] == MERGE:
            if split_tag(tags[j])[1]:
                fol_app = True
            j += 1
        if fol_app:
            ins.add(j)
        if sc not in (KEEP, MERGE):
            span = " ".join(tokens[i:j])
            res = apply_script(span, sc)
            if res is not None and res != span:
                mod.update(range(i, j))
        if app:
            ins.add(j)
        i = j
    return mod, ins
