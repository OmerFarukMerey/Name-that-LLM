#!/bin/zsh
# usage: stack_night.sh <scratch dir>        after ntl-stack-a and ntl-stack-b are COMPLETE
# Fetches their terms and runs every analysis of the ensemble on the 18-class passages; the logs go to outputs/stack.
cd /Users/ofm/Desktop/Kaggle/Name-that-LLM
S=$1; PY=/opt/anaconda3/bin/python; OUT=outputs/stack; mkdir -p $OUT $S/stack_a $S/stack_b
export PYTHONPATH=src:experiments:kaggle/bicluster
for k in a b; do
  (cd kaggle/tools && $PY kgl.py kernels output omerfarukmerey/ntl-stack-$k -p $S/stack_$k -o --page-size 200 --file-pattern '^(terms\.npz|fresh_truth\.csv)$' 2>&1 | grep -v Warning | tail -2)
  [ -s $S/stack_$k/terms.npz ] && [ -s $S/stack_$k/fresh_truth.csv ] || { echo "no output of ntl-stack-$k"; exit 1; }
  cp $S/stack_$k/ntl-stack-$k.log $OUT/ 2>/dev/null
  $PY -c "
import json, sys
t = ''.join(e.get('data', '') for e in json.load(open('$OUT/ntl-stack-$k.log')))
print('\n'.join(l[:42] for l in t.split('\n') if ' BA 0' in l and l.startswith(('lp__', 'bicl__'))))" 2>/dev/null
done
A="$S/stack_a $S/stack_b"; V=$S/twmodel/votes.npz
run() { n=$1; shift; echo "=== $n $(date -u +%H:%M:%S)"; $PY "$@" > $OUT/$n.log 2>&1 || echo "$n FAILED: $(tail -2 $OUT/$n.log)"; }
run exp150c_plain experiments/exp150c_ngram_mix.py $S $S/ngram/pred_full_plain.npz ${=A} --votes $V
run exp150c_style35 experiments/exp150c_ngram_mix.py $S $S/ngram/pred_full_style35.npz ${=A} --votes $V
run exp137 experiments/exp137_stack_twins.py $S ${=A} --votes $V
run exp131_plain experiments/exp131_fit_stack.py $S/stack_plain.json ${=A}
run exp131_style experiments/exp131_fit_stack.py $S/stack_style.json ${=A} --style
run exp131_joint_plain experiments/exp131_fit_stack.py $S/stack_joint_plain.json ${=A} --lp ngram=$S/ngram/pred_full_style35.npz --votes $V
run exp131_joint_style experiments/exp131_fit_stack.py $S/stack_joint_style.json ${=A} --lp ngram=$S/ngram/pred_full_style35.npz --votes $V --style
run exp144 experiments/exp144_stack_shapes.py $S ${=A}
cat > $S/plans.json <<'PLANS'
{"as submitted": [["bicl_phi4", 1.0], ["bicl_q14", 1.0], ["bicl_mistral", 0.8], ["bicl_gemma", 0.8], ["bicl_qwen32", 0.8]],
 "without Qwen3-32B": [["bicl_phi4", 1.0], ["bicl_q14", 1.0], ["bicl_mistral", 0.8], ["bicl_gemma", 0.8]],
 "without Gemma": [["bicl_phi4", 1.0], ["bicl_q14", 1.0], ["bicl_mistral", 0.8], ["bicl_qwen32", 0.8]],
 "without Mistral": [["bicl_phi4", 1.0], ["bicl_q14", 1.0], ["bicl_gemma", 0.8], ["bicl_qwen32", 0.8]],
 "large readers below 0.6 only": [["bicl_phi4", 1.0], ["bicl_q14", 1.0], ["bicl_mistral", 0.6], ["bicl_gemma", 0.6], ["bicl_qwen32", 0.6]],
 "large readers everywhere": [["bicl_phi4", 1.0], ["bicl_q14", 1.0], ["bicl_mistral", 1.0], ["bicl_gemma", 1.0], ["bicl_qwen32", 1.0]],
 "the two fast ones": [["bicl_phi4", 1.0], ["bicl_q14", 1.0]]}
PLANS
run exp146 experiments/exp146_plan.py $S $S/plans.json ${=A} --votes $V
echo "=== done $(date -u +%H:%M:%S)"
