"""Stand-in for v1_promptrec.py: ntl-promptrec's train requests for the query ids (FAKE_FAIL_Q=1: exit 1)."""
import argparse, json, os, sys
import pandas as pd
ap = argparse.ArgumentParser()
for k in ("--model", "--csv", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
if os.environ.get("FAKE_FAIL_Q"):
    sys.exit(1)
REQ = json.load(open("/Users/ofm/Desktop/Kaggle/Name-that-LLM/outputs/exp087/promptrec/out/promptrec.json", encoding="utf-8"))
ids = pd.read_csv(a.csv, dtype={"id": str}).id.tolist()
json.dump({i: REQ[i] for i in ids}, open(a.out, "w", encoding="utf-8"))
print(len(ids), "requests (fake)")
