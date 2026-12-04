#!/usr/bin/env bash
# dev helper: run one worker trial against a fresh server.  run_one.sh <framework> <scenario> [seed]
cd "$(dirname "$0")"
fw=$1; scn=$2; seed=${3:-1}
case $fw in hoppers|raw) PY=../.venv/bin/python;; *) PY=envs/$fw/bin/python;; esac
export PYTHONPATH=$PWD
SCJ=$(../.venv/bin/python -c "import json,sys;from hopeval.scenarios import REGISTRY as R;print(json.dumps(R['$scn'].to_dict()))")
LAT=$(../.venv/bin/python -c "import json;from hopeval.scenarios import REGISTRY as R;print(json.dumps(R['$scn'].latency or ''))" | sed 's/^"\(.*\)"$/\1/;s/null//')
../.venv/bin/python -m hopeval.server --port 0 --seed $seed ${LAT:+--latency "$LAT"} > /tmp/hop_srv.$$ 2>&1 &
SP=$!; sleep 1; PORT=$(awk '/PORT/{print $2}' /tmp/hop_srv.$$)
$PY -m hopeval.worker --framework $fw --scenario-json "$SCJ" --seed $seed --base-url http://127.0.0.1:$PORT 2>&1 | tail -${TAILN:-4} | cut -c1-${CUT:-1800}
kill $SP
