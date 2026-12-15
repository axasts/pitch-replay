"""Print one table row per audit JSON and the mean score."""

import glob
import json
import sys

paths = sorted(p for pattern in sys.argv[1:] for p in glob.glob(pattern))
rules = None
scores = []
for path in paths:
    result = json.load(open(path, encoding="utf-8"))
    values = {f["rule"]: f["count"] for f in result["findings"]}
    if rules is None:
        rules = list(values)
        print("clip".ljust(28), "score", *(r[:10].rjust(10) for r in rules))
    scores.append(result["score"])
    print(
        path.split("\\")[-1].split("/")[-1][:28].ljust(28),
        f"{result['score']:5.1f}",
        *(f"{values.get(r, 0):10.2f}" for r in rules),
    )
if scores:
    print(f"mean score {sum(scores) / len(scores):.2f} over {len(scores)} clips")
