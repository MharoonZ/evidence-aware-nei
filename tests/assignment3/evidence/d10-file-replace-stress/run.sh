#!/bin/bash
# Usage: bash run.sh <label>   (run from the project folder)
D=tests/assignment3/evidence/d10-file-replace-stress; T=$(mktemp -d)/checkpoints.json; echo '{"a":1}' > "$T"
{ echo "# $1: 400 atomic writes while a second process reads the same file every 5 ms"; node $D/reader.mjs "$T" 12000 5 & python $D/writer.py "$T" 400; wait; } 2>&1 | tee $D/$1.txt
