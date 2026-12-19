"""Compare two study-section fit runs: per-section classes, scores, coverage and verdicts,
the recommended section, and the reviewers whose class changed.

    python workflow/scripts/compare_fit.py OLD/fit/section_fit.json NEW/fit/section_fit.json
"""
import json
import sys
from collections import Counter

old, new = (json.load(open(p)) for p in sys.argv[1:3])


def table(r):
    return {s["section"]: s for s in r["sections"]}


to, tn = table(old), table(new)
print("section  classes core/adjacent/peripheral/outside/unknown | score | aims covered | verdict")
for sec in sorted(set(to) | set(tn)):
    for label, t in (("old", to), ("new", tn)):
        s = t.get(sec)
        if s:
            c = s["classes"]
            cls = "/".join(str(c.get(k, 0)) for k in ("core", "adjacent", "peripheral", "outside", "unknown"))
            print(f"{sec:6} {label}: {cls:18} | {s['score']:.2f} | {len(s['aims_covered'])}/{len(s['coverage'])}"
                  f" | {(s.get('verdict') or {}).get('verdict')}")
print("recommended:", old["recommended"], "->", new["recommended"])
ko = {m["key"]: m for m in old["members"]}
kn = {m["key"]: m for m in new["members"]}
moved = [(k, ko[k]["class"], kn[k]["class"]) for k in ko if k in kn and ko[k]["class"] != kn[k]["class"]]
print(f"{len(moved)} of {len(kn)} reviewers changed class:", Counter((a, b) for _, a, b in moved).most_common())
for k, a, b in moved[:15]:
    print(f"  {kn[k]['name']} ({', '.join(kn[k]['sections'])}): {a} -> {b}")
