#!/bin/bash
# Author: Ketney Otto
# Startup script of a JOB VM. Started by `python cloud/sbrew_cloud.py run ...`; everything it needs comes from the instance metadata:
#   sbrew-run-id, sbrew-code-uri (gs:// tarball of the repository), sbrew-out-uri (gs:// folder for the results),
#   sbrew-cmd (the shell command to run in the repository root), sbrew-timeout-s, sbrew-procs (optional worker count).
# It reports its state in the guest attributes sbrew/status and sbrew/progress, uploads results.tar (the files that the job created or
# changed under results/), job.log and meta.json, and powers the VM off. The launcher deletes the VM afterwards.
set -u
MDURL=http://metadata.google.internal/computeMetadata/v1/instance
md() { curl -fsS -H 'Metadata-Flavor: Google' "$MDURL/attributes/$1" 2>/dev/null; }
ga() { curl -fsS -X PUT -H 'Metadata-Flavor: Google' --data "$2" "$MDURL/guest-attributes/sbrew/$1" >/dev/null 2>&1 || true; }

WORK=/work
[ -f $WORK/.finished ] && exit 0                    # a reboot must not rerun the job
mkdir -p $WORK && cd $WORK
RUN_ID=$(md sbrew-run-id); CODE_URI=$(md sbrew-code-uri); OUT_URI=$(md sbrew-out-uri)
TIMEOUT_S=$(md sbrew-timeout-s || echo 10800); PROCS=$(md sbrew-procs || true)
MACHINE=$(curl -fsS -H 'Metadata-Flavor: Google' "$MDURL/machine-type" | sed 's#.*/##')
NPROC=$(nproc)
[ -n "${PROCS:-}" ] || PROCS=$NPROC

ga status STARTING
if ! gcloud storage cp "$CODE_URI" $WORK/code.tgz --quiet >$WORK/setup.log 2>&1 || ! tar -xzf $WORK/code.tgz -C $WORK >>$WORK/setup.log 2>&1; then
    ga status "FAILED: could not fetch the code"; gcloud storage cp $WORK/setup.log "$OUT_URI/job.log" --quiet || true; poweroff; exit 1
fi
md sbrew-cmd | sed 's/\r$//' > $WORK/cmd.sh
cd $WORK/code

export PATH=/opt/sbrew-venv/bin:$PATH PYTHON=/opt/sbrew-venv/bin/python SBREW_PROCESSES=$PROCS PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
touch $WORK/.start
T0=$(date +%s)
ga status RUNNING
(
  echo "run $RUN_ID on $MACHINE ($NPROC vCPU), SBREW_PROCESSES=$PROCS, $(python --version 2>&1), started $(date -u +%FT%TZ)"
  echo "\$ $(cat $WORK/cmd.sh)"
  timeout --signal=TERM --kill-after=60 "$TIMEOUT_S" bash $WORK/cmd.sh
) >$WORK/job.log 2>&1 &
JOB=$!
while kill -0 $JOB 2>/dev/null; do
    ga progress "$(tail -c 300 $WORK/job.log | tr -c '[:print:]' ' ' | tr -s ' ')"
    sleep 15
done
wait $JOB; RC=$?
T1=$(date +%s)

cd $WORK/code
if [ -d results ] && find results -type f -newer $WORK/.start | grep -q .; then
    find results -type f -newer $WORK/.start -print0 | tar --null -T - -cf $WORK/results.tar
fi
cat > $WORK/meta.json <<EOF
{"run_id": "$RUN_ID", "machine_type": "$MACHINE", "vcpus": $NPROC, "sbrew_processes": $PROCS, "exit_code": $RC,
 "wall_seconds": $((T1 - T0)), "finished_utc": "$(date -u +%FT%TZ)", "python": "$(python --version 2>&1)",
 "env": "$(cat /opt/sbrew-env-versions.txt 2>/dev/null)", "cmd": $(python -c 'import json,sys; print(json.dumps(open(sys.argv[1]).read().strip()))' $WORK/cmd.sh)}
EOF
UP=(job.log meta.json); [ -f $WORK/results.tar ] && UP+=(results.tar)
( cd $WORK && gcloud storage cp "${UP[@]}" "$OUT_URI/" --quiet ) >>$WORK/upload.log 2>&1 || { ga status "FAILED: upload"; RC=99; }

touch $WORK/.finished
if [ "$RC" -eq 0 ]; then ga status DONE; else ga status "FAILED: exit code $RC"; fi
ga progress "finished, exit code $RC, wall $((T1 - T0)) s"
sync
poweroff
