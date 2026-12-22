"""The first notebooks of the score-sorted Code tab with the public-LB score of each author's team (the API listing has
no scores; a notebook's score is at most its author's team score). Read-only.

    python kaggle/tools/top_check.py [n=6]
"""
import glob
import os
import re
import subprocess
import sys
import tempfile

import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
out = subprocess.run([sys.executable, os.path.join(here, "top_kernels2.py"), str(n)], capture_output=True, text=True).stdout
refs = re.findall(r"'ref': '([^']+)'", out)
tmp = tempfile.mkdtemp()
subprocess.run([sys.executable, os.path.join(here, "kgl.py"), "competitions", "leaderboard", "name-that-llm", "-d", "-p", tmp],
               capture_output=True)
subprocess.run(["unzip", "-o", "-q", glob.glob(tmp + "/*.zip")[0], "-d", tmp])
lb = pd.read_csv(glob.glob(tmp + "/*.csv")[0])
members = lb.TeamMemberUserNames.fillna("").str.split(",")
for i, ref in enumerate(refs, 1):
    user = ref.split("/")[0]
    m = lb[members.apply(lambda names: user in [x.strip() for x in names])]
    print(i, ref, "| team score", "?" if m.empty else f"{m.Score.iloc[0]:.3f}")
print("teams >= 0.758 / 0.759 / 0.760 / 0.770 / 0.780:", *[int((lb.Score >= t).sum()) for t in (0.758, 0.759, 0.760, 0.770, 0.780)])
ours = lb[members.apply(lambda names: "omerfarukmerey" in [x.strip() for x in names])]
print("ours: rank", int(ours.Rank.iloc[0]), "score", f"{ours.Score.iloc[0]:.3f}")
