"""Print the text of a Kaggle kernel .log (JSON list of stream events).

Usage: python tools/showlog.py LOGFILE [START_MARKER] [MAX_CHARS]
"""
import json
import sys

path = sys.argv[1]
marker = sys.argv[2] if len(sys.argv) > 2 else ""
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
with open(path, encoding="utf-8") as f:
    text = "".join(e.get("data", "") for e in json.load(f))
i = text.find(marker) if marker else 0
print(text[max(i, 0):max(i, 0) + limit])
