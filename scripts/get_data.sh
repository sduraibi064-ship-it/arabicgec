#!/usr/bin/env bash
# Downloads QALB-2014/2015 (research licence) and ZAEBUC (CC BY-NC-SA 4.0) via the CAMeL Lab
# arabic-gec repository. By running this script you accept the dataset licences. Data are not redistributed.
set -euo pipefail
DEST=${GEC_DATA:-$HOME/gec_data}
TMP=$(mktemp -d)
git clone --depth 1 https://github.com/CAMeL-Lab/arabic-gec "$TMP/arabic-gec"
mkdir -p "$DEST"
cp -r "$TMP/arabic-gec/data/alignments" "$DEST/alignments"
cp -r "$TMP/arabic-gec/data/m2edits" "$DEST/m2edits"
cp -r "$TMP/arabic-gec/data/gec/QALB-0.9.1-Dec03-2021-SharedTasks/data" "$DEST/qalb"
cp "$TMP/arabic-gec/data/gec/QALB-0.9.1-Dec03-2021-SharedTasks/LICENSE.txt" "$DEST/qalb/LICENSE.txt"
cp -r "$TMP/arabic-gec/data/gec/QALB-0.9.1-Dec03-2021-SharedTasks/m2Scripts" "$DEST/m2Scripts"
echo "Data in $DEST"
