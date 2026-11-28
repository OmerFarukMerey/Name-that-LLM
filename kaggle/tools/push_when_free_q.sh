#!/bin/zsh
# usage: [MIN_FREE_S=14400] push_when_free_q.sh kernel [kernel ...]   push_when_free.sh with a quota guard: a push is tried only
# while the weekly free GPU quota left (total - used - reserved by running sessions) is at least MIN_FREE_S, so a
# new session cannot run into pay-to-scale even if every session runs long; retries every 60 s for up to 4 h
S=/private/tmp/claude-501/-Users-ofm-Desktop-Kaggle-Name-that-LLM/0ad83a29-2ffe-4376-89b7-1dacba45d40b/scratchpad
cd /Users/ofm/Desktop/Kaggle/Name-that-LLM
MIN_FREE_S=${MIN_FREE_S:-14400}
free_s() {
  (cd kaggle/tools && /opt/anaconda3/bin/python kglrun.py python gpu_quota.py 2>/dev/null) | /opt/anaconda3/bin/python -c "
import ast, sys
for l in sys.stdin:
    if l.startswith('gpu_quota '):
        q = ast.literal_eval(l[len('gpu_quota '):])
        s = lambda k: float(str(q.get(k, '0s')).rstrip('s').split('.')[0] or 0)
        print(int(s('totalTimeAllowed') - s('timeUsed') - s('timeReserved')))"
}
names=()
for p in "$@"; do
  [[ $p == */* ]] && k=${p:t} || { k=$p; p=kaggle/nlm/$p; }
  for i in $(seq 1 240); do
    f=$(free_s)
    if [[ -z $f || $f -lt $MIN_FREE_S ]]; then
      echo "$(date -u +%H:%M:%S) $k: free GPU quota ${f:-unknown} s < $MIN_FREE_S, not pushing"
      sleep 60; continue
    fi
    r=$(/opt/anaconda3/bin/python $S/tools/kgl.py kernels push -p $p 2>&1 | grep -v Warning)
    echo "$(date -u +%H:%M:%S) $k (free $f s): $(echo "$r" | tail -1 | cut -c1-160)"
    echo "$r" | grep -q "successfully pushed" && { names+=($k); break; }
    echo "$r" | grep -qE "Maximum batch GPU session|ConnectionError|NameResolution|Max retries|timed out" \
      || { echo "push of $k failed, skipped"; break; }
    sleep 60
  done
done
[ ${#names} = 0 ] && { echo "nothing pushed"; exit 1; }
$S/tools/wait_kernels.sh $names
