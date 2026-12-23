#!/bin/zsh
# usage: recommit_submit.sh "YYYY-MM-DD HH:MM:SS" kernel [kernel ...]      (UTC time; messages in MSG below)
# For kernels that already have a version and must get a new one (2026-12-23: the Mistral NF4 kernel they mounted was
# deleted, so every committed version would have crashed in the scoring run):
# 0. wait for the kernel sources named in NEED to be complete; 1. push every listed kaggle/bicluster/<kernel> again, one
# at a time, and note the version number Kaggle gives it; 2. verify each (verify_commit.py on the latest version, and its
# stored sources: the needed kernels present, none "deleted/"); 3. wait (wall clock) for the given time; 4. submit the
# verified ones in the listed order, each with its new version; 5. wait for their scores.
# Nothing here makes anything public: the builds are private and stay private.
cd /Users/ofm/Desktop/Kaggle/Name-that-LLM/kaggle/tools
PY=/opt/anaconda3/bin/python
kt() { $PY -c "
import subprocess, sys
try:
    r = subprocess.run([sys.executable, 'kgl.py'] + sys.argv[1:], capture_output=True, text=True, timeout=150)
    print((r.stdout + r.stderr).strip())
except subprocess.TimeoutExpired:
    print('TIMEOUT')
" "$@" | grep -v Warning; }
V=/private/tmp/claude-501/s/266829341968/scratchpad/verify
NEED=(${=NEED:-omerfarukmerey/ntl-mistral-nf4-p})
M3="0.769 line (lean base + three Bi-Cluster readers Phi-4, Qwen3-14B, Mistral-24B at share 0.7)"
typeset -A MSG PREV VER
MSG=(ntl-bicl-m3-n20 "$M3, native q8 share 0.20 (was 0.40; +0.002 alone)"
     ntl-bicl-m3-n10 "$M3, native q8 share 0.10"
     ntl-bicl-m3-n00 "$M3, without the native q8 step (about an hour shorter)"
     ntl-bicl-m3-n20-p55 "$M3, native q8 share 0.20, Phi-4 / Qwen3-14B weights 55 / 45 of their pair (public forks: +0.004 on two readers), Mistral's share unchanged"
     ntl-bicl-m3-n20-p70 "$M3, native q8 share 0.20, Phi-4 / Qwen3-14B weights 70 / 30 of their pair, Mistral's share unchanged"
     ntl-bicl-m3-n20-p55-k07 "$M3, native q8 share 0.20, Phi-4 / Qwen3-14B 55 / 45, Kimi probe weight 0.07"
     ntl-bicl-m3-n00-p55 "$M3, without the native q8 step (about an hour shorter), Phi-4 / Qwen3-14B 55 / 45"
     ntl-bicl-m4-n00-p55 "$M3 + a fourth reader, Gemma-4 31B (NF4 text-only copy, weight 0.265), without the native q8 step, Phi-4 / Qwen3-14B 55 / 45"
     ntl-bicl-m4-n20-p55 "$M3 + a fourth reader, Gemma-4 31B (NF4 text-only copy, weight 0.265), native q8 share 0.20, Phi-4 / Qwen3-14B 55 / 45")
# versions that exist already (a push that times out is taken to have made the next one)
PREV=(ntl-bicl-m3-n20-p55 1 ntl-bicl-m3-n00 1 ntl-bicl-m3-n00-p55 1 ntl-bicl-m4-n00-p55 1 ntl-bicl-m4-n20-p55 2)
target=$(date -u -j -f "%Y-%m-%d %H:%M:%S" "$1" +%s); shift
for k in "$@"; do
  [ -z "${MSG[$k]}" ] && { echo "no message for $k, stopping"; exit 1; }
  [ -z "${PREV[$k]}" ] && { echo "no known version for $k, stopping"; exit 1; }
  grep -q '"is_private": true' ../bicluster/$k/kernel-metadata.json || { echo "$k is not private: stopping"; exit 1; }
  for s in $NEED; do grep -q "\"$s\"" ../bicluster/$k/kernel-metadata.json || { echo "$k does not list $s: stopping"; exit 1; }; done
done
st() { for i in 1 2 3 4 5; do s=$(kt kernels status $1 | tail -1); echo "$s" | grep -q "KernelWorkerStatus\|denied\|404" && break; sleep 30; done; echo "$s"; }

# 0. the kernel sources
for s in $NEED; do
  while true; do x=$(st $s); echo "$x" | grep -qE "COMPLETE|ERROR|CANCEL|denied|404" && break; sleep 60; done
  echo "$(date -u +%H:%M:%S) source $s: $(echo $x | sed 's/.*status //' | cut -c1-60)"
  echo "$x" | grep -q COMPLETE || { echo "source $s is not complete: stopping"; exit 1; }
  kt kernels files $s | grep -q "config.json" || { echo "source $s has no config.json in its output: stopping"; exit 1; }
done

# 1. new versions, one at a time
for k in "$@"; do
  VER[$k]=""
  for i in $(seq 1 60); do
    r=$(kt kernels push -p ../bicluster/$k | tail -1)
    echo "$(date -u +%H:%M:%S) push $k: $r"
    if echo "$r" | grep -q "successfully pushed"; then VER[$k]=$(echo "$r" | sed -n 's/.*Kernel version \([0-9][0-9]*\) successfully pushed.*/\1/p'); break; fi
    sleep 60
    if echo "$r" | grep -q TIMEOUT && st omerfarukmerey/$k | grep -qE "RUNNING|QUEUED"; then
      p=${PREV[$k]}; VER[$k]=$((p + 1)); echo "  ($k is running after a timed-out push: taking version ${VER[$k]})"; break
    fi
  done
  [ -z "${VER[$k]}" ] && { echo "$k: no push went through"; continue; }
  [ "${VER[$k]}" -le "${PREV[$k]}" ] && { echo "$k: version ${VER[$k]} is not new, not submitting it"; VER[$k]=""; continue; }
  # the status may still show the previous version for a moment: first see the new run start, then wait for its end
  for j in $(seq 1 12); do st omerfarukmerey/$k | grep -qE "RUNNING|QUEUED" && break; sleep 12; done
  while true; do s=$(st omerfarukmerey/$k); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break; sleep 30; done
  echo "$(date -u +%H:%M:%S) commit $k v${VER[$k]}: $(echo $s | sed 's/.*status //')"
done

# 2. verification
ok=()
for k in "$@"; do
  [ -z "${VER[$k]}" ] && { echo "NOT VERIFIED $k (no new version)"; continue; }
  d=$V/$k-v${VER[$k]}; rm -rf $d; mkdir -p $d
  if $PY kglrun.py $PY verify_commit.py omerfarukmerey/$k ../bicluster/$k $d 2>&1 | grep -v Warning | grep -q "ALL OK"; then
    src=$($PY -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['kernel_sources']))" $d/pull/kernel-metadata.json)
    good=1; echo "$src" | grep -q "deleted/" && good=0
    for s in $NEED; do echo " $src " | grep -q " $s " || good=0; done
    if [ $good = 1 ]; then ok+=($k); echo "verified $k v${VER[$k]} (sources: $src)"; else echo "NOT VERIFIED $k: sources $src"; fi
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
    r=$(kt competitions submit name-that-llm -k omerfarukmerey/$k -v ${VER[$k]} -f submission.parquet -m "$k: ${MSG[$k]}" | tail -2)
    echo "$(date -u +%H:%M:%S) submit $k v${VER[$k]}: $(echo $r | tr '\n' ' ')"
    echo "$r" | grep -qi "remaining\|success" && { n=$((n+1)); break; }
    # a timed-out call may still have gone through: look for it before trying again
    sleep 30
    kt competitions submissions name-that-llm --csv | sed -n '2,8p' | grep -q "\"\?$k: " && { echo "  (found $k in the submission list)"; n=$((n+1)); break; }
    sleep 30
  done
done
[ $n = 0 ] && { echo "nothing submitted"; exit 1; }
kt competitions submissions name-that-llm --csv | sed -n "2,$((n+1))p" | cut -c1-110

# 5. scores
prev=""
while true; do
  out=$(kt competitions submissions name-that-llm --csv | grep -v TIMEOUT | sed -n "2,$((n+1))p" | awk -F, '{print $1, $(NF-2), $(NF-1)}')
  if [ -n "$out" ] && [ "$out" != "$prev" ]; then echo "$(date -u '+%Y-%m-%d %H:%M:%S')"; echo "$out"; prev="$out"; fi
  [ -n "$out" ] && ! echo "$out" | grep -q PENDING && { echo "ALL SCORED $(date -u +%H:%M)"; break; }
  sleep 240
done
