#!/usr/bin/env bash
# Builds the Python-3 port of the official QALB/NUS M2 scorer (mechanical print/iteritems/decode edits).
set -euo pipefail
DEST=${M2DIR:-$HOME/m2py3}; mkdir -p "$DEST"; cp "${GEC_DATA:-$HOME/gec_data}"/m2Scripts/*.py "$DEST/"
python3 - "$DEST" <<'PY'
import re, sys, os
d = sys.argv[1]
for f in ['levenshtein.py', 'm2scorer.py', 'util.py']:
    p = os.path.join(d, f); s = open(p, encoding='utf8').read()
    s = re.sub(r'print >> sys\.stderr, (.*)', r'print(\1, file=sys.stderr)', s)
    s = re.sub(r'^(\s*)print "(.*)$', lambda m: m.group(1) + 'print("' + m.group(2) + ')', s, flags=re.M)
    s = re.sub(r'^(\s*)print ""\s*$', r'\1print("")', s, flags=re.M)
    s = s.replace('.iteritems()', '.items()').replace('xrange(', 'range(')
    s = s.replace('.encode("utf8")', '').replace(".decode('utf8')", '').replace('.decode("utf8")', '').replace('print(""))', 'print("")')
    open(p, 'w', encoding='utf8').write(s)
PY
cd "${GEC_DATA:-$HOME/gec_data}/m2Scripts" && python3 "$DEST/m2scorer.py" sample.hyp-no-id sample.m2 | head -4
