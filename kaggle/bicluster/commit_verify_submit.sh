#!/bin/zsh
# usage: commit_verify_submit.sh "YYYY-MM-DD HH:MM:SS" kernel [kernel ...]      (UTC time; messages in MSG below)
# 1. commit every listed kaggle/bicluster/<kernel> that has no finished run yet, one after another (a push is retried
#    while two GPU sessions are busy); 2. verify each commit (verify_commit.py: pulled code == build, 3 rows, no
#    traceback); 3. wait (wall clock) for the given time; 4. submit the verified ones in the listed order; 5. wait for
#    their scores. Nothing here makes anything public: the builds are private and stay private.
cd /Users/ofm/Desktop/Kaggle/Name-that-LLM/kaggle/tools
PY=/opt/anaconda3/bin/python
K=($PY kgl.py)
kt() { $PY -c "
import subprocess, sys
try:
    r = subprocess.run([sys.executable, 'kgl.py'] + sys.argv[1:], capture_output=True, text=True, timeout=150)
    print((r.stdout + r.stderr).strip())
except subprocess.TimeoutExpired:
    print('TIMEOUT')
" "$@" | grep -v Warning; }
V=/private/tmp/claude-501/s/266829341968/scratchpad/verify
BASE="0.764 line (lean base: 27B reader + DeBERTa + n-gram core, Bi-Cluster readers Phi-4 and Qwen3-14B, Flash gate, Kimi probe 0.08)"
M3="0.769 line (lean base + three Bi-Cluster readers Phi-4, Qwen3-14B, Mistral-24B at share 0.7)"
M4="0.773 line (lean base + four Bi-Cluster readers Phi-4, Qwen3-14B, Mistral-24B, Gemma-4 31B at share 0.7, native q8 off)"
typeset -A MSG
MSG=(ntl-bicl-lean-s85 "$BASE with the readers at share 0.85 (0.764 = 0.7)"
     ntl-bicl-lean-s100 "$BASE with the readers at share 1.0 (the base blend is the readers alone before native q8)"
     ntl-bicl-lean-s70-c30 "$BASE, share 0.7, GPT class-tag reader weight 0.30 (was 0.60)"
     ntl-bicl-lean-s70-d100 "$BASE, share 0.7, + one author per prompt group (exact distinct-author marginals on the blend, weight 1.0)"
     ntl-bicl-lean-s70-n20 "$BASE, share 0.7, native q8 share 0.20 (was 0.40)"
     ntl-bicl-lean-s70-m3 "$BASE, share 0.7, + a third reader: Mistral-Small-24B in NF4 with a run-time LoRA, read from our private NF4 copy (published weights 0.118 / 0.154 / 0.299)"
     ntl-bicl-m3-n20 "$M3, native q8 share 0.20 (was 0.40; +0.002 alone)"
     ntl-bicl-m3-n10 "$M3, native q8 share 0.10"
     ntl-bicl-m3-n00 "$M3, without the native q8 step"
     ntl-bicl-m3-n20-s80 "$M3, native q8 share 0.20, readers' share 0.8"
     ntl-bicl-m3-n20-p55 "$M3, native q8 share 0.20, Phi-4 / Qwen3-14B weights 55 / 45 of their pair (public forks: +0.004 on two readers), Mistral's share unchanged"
     ntl-bicl-m3-n20-p70 "$M3, native q8 share 0.20, Phi-4 / Qwen3-14B weights 70 / 30 of their pair, Mistral's share unchanged"
     ntl-bicl-m3-n20-p55-k07 "$M3, native q8 share 0.20, Phi-4 / Qwen3-14B 55 / 45, Kimi probe weight 0.07"
     ntl-bicl-m3-n00-p55 "$M3, without the native q8 step (about an hour shorter), Phi-4 / Qwen3-14B 55 / 45"
     ntl-bicl-m4-n00-p55 "$M3 + a fourth reader, Gemma-4 31B (NF4 text-only copy, weight 0.265), without the native q8 step, Phi-4 / Qwen3-14B 55 / 45"
     ntl-bicl-m4-n20-p55 "$M3 + a fourth reader, Gemma-4 31B (NF4 text-only copy, weight 0.265), native q8 share 0.20, Phi-4 / Qwen3-14B 55 / 45"
     ntl-bicl-m5-n00-p55 "$M4, Phi-4 / Qwen3-14B 55 / 45, + a fifth reader: OLMo-3.1 32B (NF4 copy, published weight 0.164)"
     ntl-bicl-m5-n00 "$M4 + the OLMo-3.1 32B reader, with the published Phi-4 / Qwen3-14B weights (0.118 / 0.154): the team's five-reader weights"
     ntl-bicl-m4-n00 "$M4 with the published Phi-4 / Qwen3-14B weights (0.118 / 0.154) instead of 55 / 45"
     ntl-bicl-m5q-k6 "$M4, Phi-4 / Qwen3-14B 55 / 45, + a fifth reader: Qwen3-32B (NF4 copy, weight 0.30); up to 6 passages of a prompt read together; time limits on the later stages"
     ntl-bicl-m6q-k6-o8 "as ntl-bicl-m5q-k6 + a sixth reader: OLMo-3.1 32B (weight 0.164); the four large readers read only prompt groups that still hold a passage below probability 0.8"
     ntl-bicl-m6q-k6-nd-o8 "as ntl-bicl-m6q-k6-o8, without the DeBERTa member"
     ntl-bicl-m6q-k6-s80-o8 "as ntl-bicl-m6q-k6-o8, readers' share of the base blend 0.8 (was 0.7)"
     ntl-bicl-m6q-k6-o8-sp "as ntl-bicl-m6q-k6-o8; two passages of a prompt group whose author the mix so far takes for the same with probability above 0.35 are read in different clusters (the readers assume that all authors of a group differ)"
     ntl-bicl-m6q-k6-g72-o8 "as ntl-bicl-m6q-k6-o8, GLM stage with the reader team's own weights (hybrid alpha 0.60, marginal weight 0.72, cover 0.42; were 0.55 / 1.2 / 0.40)"
     ntl-bicl-m5q-tw30-cd "0.773 line with five Bi-Cluster readers (Phi-4, Qwen3-14B, Mistral-24B, Gemma-4 31B, Qwen3-32B) in groups of 6, no DeBERTa, the reader team's GLM weights + topic twins: labelled public answers on a passage's subject vote for its author (weight 0.3) + equal sibling labels inside a prompt separated when it is cheap (Roman Tamrazov's step)"
     ntl-bicl-m5q-tw30-cd-k2 "as ntl-bicl-m5q-tw30-cd + the 8% least certain GLM decisions taken again with Kimi-K3's likelihoods"
     ntl-bicl-m5q-tf40-cd "0.773 line with five Bi-Cluster readers (Phi-4, Qwen3-14B, Mistral-24B, Gemma-4 31B, Qwen3-32B) in groups of 6, no DeBERTa, the reader team's GLM weights + topic twins: labelled public answers on a passage's subject vote for its author, the choice inside a vendor by a model fitted for it (weight 0.4) + equal sibling labels inside a prompt separated when it is cheap (Roman Tamrazov's step)"
     ntl-bicl-m5q-tf30-ng "as ntl-bicl-m5q-tf40-cd (votes at 0.3) + our own n-gram model, fitted on 465,000 public passages, in place of the public n-gram core (weight 0.4)"
     ntl-bicl-m5q-tf40-cd-k2 "as ntl-bicl-m5q-tf40-cd + the 8% least certain GLM decisions taken again with Kimi-K3's likelihoods")
target=$(date -u -j -f "%Y-%m-%d %H:%M:%S" "$1" +%s); shift
for k in "$@"; do [ -z "${MSG[$k]}" ] && { echo "no message for $k, stopping"; exit 1; }; done
st() { for i in 1 2 3 4 5; do s=$(kt kernels status omerfarukmerey/$1 | tail -1); echo "$s" | grep -q "KernelWorkerStatus\|denied\|404" && break; sleep 30; done; echo "$s"; }

# 1. commits, one at a time
for k in "$@"; do
  grep -q '"is_private": true' ../bicluster/$k/kernel-metadata.json || { echo "$k is not private: stopping"; exit 1; }
  s=$(st $k)
  if ! echo "$s" | grep -qE "COMPLETE|RUNNING|QUEUED"; then
    for i in $(seq 1 60); do
      r=$(kt kernels push -p ../bicluster/$k | tail -1)
      echo "$(date -u +%H:%M:%S) push $k: $r"
      echo "$r" | grep -q "successfully pushed" && break
      sleep 60
      # a push that timed out may have gone through: a second push would make a version 2, and version 1 is submitted
      st $k | grep -qE "COMPLETE|RUNNING|QUEUED" && { echo "  ($k has a run: not pushing again)"; break; }
    done
  fi
  while true; do s=$(st $k); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break; sleep 45; done
  echo "$(date -u +%H:%M:%S) commit $k: $(echo $s | sed 's/.*status //')"
done

# 2. verification
ok=()
for k in "$@"; do
  mkdir -p $V/$k
  if $PY kglrun.py $PY verify_commit.py omerfarukmerey/$k ../bicluster/$k $V/$k 2>&1 | grep -v Warning | grep -q "ALL OK"; then
    ok+=($k); echo "verified $k"
  else
    echo "NOT VERIFIED $k (not submitted)"
  fi
done
[ ${#ok} = 0 ] && { echo "nothing verified"; exit 1; }

# 3. the slot reset (wall clock: one long sleep stalls while the Mac sleeps)
echo "$(date -u +%H:%M:%S) waiting $((target - $(date -u +%s))) s for the submit time"
while [ $(date -u +%s) -lt $target ]; do sleep 20; done

# 4. submissions
n=0
for k in $ok; do
  for i in 1 2 3; do
    r=$(kt competitions submit name-that-llm -k omerfarukmerey/$k -v 1 -f submission.parquet -m "$k: ${MSG[$k]}" | tail -2)
    echo "$(date -u +%H:%M:%S) submit $k v1: $(echo $r | tr '\n' ' ')"
    echo "$r" | grep -qi "remaining\|success" && { n=$((n+1)); break; }
    # a timed-out call may still have gone through: look for it before trying again
    sleep 30
    kt competitions submissions name-that-llm --csv | sed -n '2,8p' | grep -q "\"\?$k: " && { echo "  (found $k in the submission list)"; n=$((n+1)); break; }
    sleep 30
  done
done
[ $n = 0 ] && { echo "nothing submitted"; exit 1; }
kt competitions submissions name-that-llm --csv | sed -n "2,$((n+1))p" | cut -c1-110

# 5. scores of these submissions (found by their messages: others may be submitted meanwhile)
pat=$(printf '%s: |' $ok); pat=${pat%|}
prev=""
while true; do
  out=$(kt competitions submissions name-that-llm --csv | grep -v TIMEOUT | grep -E "$pat" | head -$n | awk -F, '{print $1, $(NF-2), $(NF-1)}')
  if [ -n "$out" ] && [ "$out" != "$prev" ]; then echo "$(date -u '+%Y-%m-%d %H:%M:%S')"; echo "$out"; prev="$out"; fi
  [ -n "$out" ] && ! echo "$out" | grep -q PENDING && { echo "ALL SCORED $(date -u +%H:%M)"; break; }
  sleep 240
done
