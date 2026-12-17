#!/usr/bin/env python3
# Author: Ketney Otto
"""Run the sbrew Monte Carlo workloads on Google Compute Engine (a big, short-lived VM per job).

    python cloud/sbrew_cloud.py setup                 # once: APIs, Cloud Storage bucket, service account
    python cloud/sbrew_cloud.py build-image           # once, and again whenever requirements.txt changes
    python cloud/sbrew_cloud.py run main              # a preset (see `presets`) ...
    python cloud/sbrew_cloud.py run --cmd "python model/run_simulation.py --K 500 --R 20 --tag test"   # ... or any command
    python cloud/sbrew_cloud.py status | fetch RUN_ID | merge RUN_ID | cleanup | presets

What `run` does: packs the working tree (code, configuration, data and the small result tables; not the trajectory files), uploads it to
Cloud Storage, starts a VM from the pre-built environment image (Python 3.11.16 and the pinned packages of requirements.txt, Numba on),
runs the command with SBREW_PROCESSES = number of vCPUs, uploads the files that the command created under results/ together with the
log, deletes the VM and downloads everything to cloud_runs/<run id>/. The VM also stops itself when the command ends or after
--timeout-h hours, and Google deletes it after --timeout-h + 10 min whatever happens, so a forgotten VM cannot run for long.
Standard library only; needs the Google Cloud CLI (`gcloud`) logged in with an account that may create VMs in the project.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

CLOUD = Path(__file__).resolve().parent
ROOT = CLOUD.parent
VM_DIR = CLOUD / "vm"
LOCAL_RUNS = Path(os.environ.get("SBREW_RUNS_DIR") or ROOT / "cloud_runs")   # where `fetch` puts the results

DEFAULTS = dict(
    study="brewery-ww",             # name of this study: prefix of the VM names and label used by `status` / `cleanup`
                                    # (another manuscript that copies cloud/ sets its own, e.g. in cloud/config.local.json)
    zone="europe-west4-b",          # Netherlands; the quota of this project is in europe-west4
    machine="n2-highcpu-96",        # default job VM, see README (benchmark table)
    boot_disk_gb=50,
    sa_name="sbrew-runner",
    timeout_h=3.0,
    image_prefix="sbrew-env",
    build_machine="e2-standard-4",
    python="3.11.16",
)

# command of each preset, run in the repository root on the VM (SBREW_PROCESSES, PYTHON are set by the VM script)
PRESETS = {
    "tests":      ("python -m pytest -q model/tests", "verification tests (about 1 min)"),
    "quick":      ("python model/run_all.py --quick", "smoke run of run_all.py: tests + K = 20, R = 5"),
    "main":       ("python model/run_simulation.py --K 2000 --R 20 --tag main",
                   "main experiment: K = 2000, R = 20, B1-B3, S0-S11 (the 67-90 min run)"),
    "structural": ("bash model/run_structural.sh", "structural family M0-M4, variants, common thresholds (19 runs, K = 200, R = 10)"),
    "robustness": ("bash model/run_robustness.sh", "robustness cases (11 runs, K = 100, R = 10)"),
    "calendars":  ("bash model/run_calendars.sh", "alternative operating calendars (6 runs, K = 200, R = 10)"),
    "all":        ("python model/run_all.py", "the full study of run_all.py (includes the CSV export and the temporal validation)"),
}

GCLOUD = shutil.which("gcloud") or shutil.which("gcloud.cmd")


def die(msg: str, code: int = 1):
    print("ERROR:", msg, file=sys.stderr)
    sys.exit(code)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gc(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run gcloud with the arguments; stdout/stderr captured. Complex values must be passed through files (cmd.exe on Windows
    would mangle quotes, & | ^ % in arguments), so all arguments used here are plain words, paths and gs:// URIs."""
    if not GCLOUD:
        die("gcloud was not found on PATH (install the Google Cloud CLI and run `gcloud auth login`)")
    p = subprocess.run([GCLOUD, *args, "--quiet"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        die(f"gcloud {' '.join(args[:4])} ... failed ({p.returncode}):\n{(p.stderr or p.stdout).strip()[-2000:]}")
    return p


def gjson(*args: str, check: bool = True):
    p = gc(*args, "--format=json", check=check)
    if p.returncode != 0:
        return None
    try:
        return json.loads(p.stdout or "null")
    except ValueError:
        return None


def load_cfg() -> dict:
    c = dict(DEFAULTS)
    f = CLOUD / "config.local.json"          # optional, not tracked by git
    if f.exists():
        c.update(json.loads(f.read_text(encoding="utf-8")))
    for k in list(DEFAULTS) + ["project", "bucket"]:
        v = os.environ.get("SBREW_GCP_" + k.upper())
        if v:
            c[k] = type(DEFAULTS[k])(v) if k in DEFAULTS else v
    if not c.get("project"):
        c["project"] = gc("config", "get-value", "project").stdout.strip()
    if not c["project"]:
        die("no project: `gcloud config set project ID`, or set SBREW_GCP_PROJECT")
    c.setdefault("bucket", f"{c['project']}-sbrew")
    c["region"] = c["zone"].rsplit("-", 1)[0]
    c["sa_email"] = f"{c['sa_name']}@{c['project']}.iam.gserviceaccount.com"
    c["account"] = gc("config", "get-value", "account").stdout.strip()
    return c


def requirements_hash() -> str:
    h = hashlib.sha256()
    h.update((ROOT / "requirements.txt").read_bytes().replace(b"\r\n", b"\n"))
    h.update((VM_DIR / "build_env.sh").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:8]


def image_name(c: dict) -> str:
    return f"{c['image_prefix']}-{requirements_hash()}"


# ----------------------------------------------------------------------------------------------------------------- setup
def cmd_setup(c: dict, a):
    log(f"project {c['project']}, account {c['account']}, region {c['region']}")
    gc("services", "enable", "compute.googleapis.com", "storage.googleapis.com", "--project", c["project"])
    uri = f"gs://{c['bucket']}"
    if gjson("storage", "buckets", "describe", uri, "--project", c["project"], check=False) is None:
        log(f"creating bucket {uri}")
        gc("storage", "buckets", "create", uri, "--project", c["project"], "--location", c["region"],
           "--uniform-bucket-level-access", "--public-access-prevention")
    rules = {"rule": [
        {"action": {"type": "Delete"}, "condition": {"age": 30, "matchesPrefix": ["code/"]}},
        {"action": {"type": "Delete"}, "condition": {"age": 180, "matchesPrefix": ["runs/"]}},
    ]}
    with tempfile.TemporaryDirectory() as d:
        lf = Path(d) / "lifecycle.json"
        lf.write_text(json.dumps(rules))
        gc("storage", "buckets", "update", uri, "--lifecycle-file", str(lf))
    log("bucket ready (code/ is deleted after 30 days, runs/ after 180 days)")
    if gjson("iam", "service-accounts", "describe", c["sa_email"], "--project", c["project"], check=False) is None:
        log(f"creating service account {c['sa_email']}")
        gc("iam", "service-accounts", "create", c["sa_name"], "--project", c["project"],
           "--display-name", "sbrew job VMs (read code, write results)")
        time.sleep(8)
    gc("storage", "buckets", "add-iam-policy-binding", uri, "--member", f"serviceAccount:{c['sa_email']}",
       "--role", "roles/storage.objectAdmin")
    log("service account may read and write only this bucket")
    q = gjson("compute", "regions", "describe", c["region"], "--project", c["project"])
    lim = {x["metric"]: x["limit"] for x in q["quotas"]}
    log("CPU quotas in %s: total %s, N2 %s, N2D %s, C2 %s, C2D %s, C3 %s, Spot (PREEMPTIBLE) %s" % (
        c["region"], lim.get("CPUS"), lim.get("N2_CPUS"), lim.get("N2D_CPUS"), lim.get("C2_CPUS"), lim.get("C2D_CPUS"),
        lim.get("C3_CPUS"), lim.get("PREEMPTIBLE_CPUS")))
    log("setup done. Next: python cloud/sbrew_cloud.py build-image")


# ------------------------------------------------------------------------------------------------------------ guest attrs
def guest_attrs(name: str, zone: str, project: str) -> dict:
    p = gc("compute", "instances", "get-guest-attributes", name, "--zone", zone, "--project", project,
           "--query-path=sbrew/", "--format=json", check=False)
    if p.returncode != 0:
        return {}
    try:
        return {x["key"]: x["value"] for x in json.loads(p.stdout)}
    except Exception:
        return {}


def vm_status(name: str, zone: str, project: str) -> str:
    p = gc("compute", "instances", "describe", name, "--zone", zone, "--project", project, "--format=value(status)", check=False)
    return p.stdout.strip() if p.returncode == 0 else "GONE"


def delete_vm(name: str, zone: str, project: str):
    if vm_status(name, zone, project) != "GONE":
        log(f"deleting VM {name}")
        gc("compute", "instances", "delete", name, "--zone", zone, "--project", project, check=False)


# ----------------------------------------------------------------------------------------------------------- build-image
def cmd_build_image(c: dict, a):
    img = image_name(c)
    if gjson("compute", "images", "describe", img, "--project", c["project"], check=False) and not a.force:
        log(f"image {img} already exists (requirements.txt unchanged); use --force to rebuild")
        return
    if a.force:
        gc("compute", "images", "delete", img, "--project", c["project"], check=False)
    name = f"{c['study']}-build-" + time.strftime("%Y%m%d-%H%M%S")
    log(f"building image {img} on temporary VM {name} ({c['build_machine']})")
    args = ["compute", "instances", "create", name, "--project", c["project"], "--zone", c["zone"],
            "--machine-type", c["build_machine"], "--image-family", "debian-12", "--image-project", "debian-cloud",
            "--boot-disk-size", "30GB", "--boot-disk-type", "pd-balanced", "--no-service-account", "--no-scopes",
            "--metadata", f"enable-guest-attributes=TRUE,sbrew-python-version={c['python']}",
            "--metadata-from-file", f"startup-script={VM_DIR / 'build_env.sh'},requirements={ROOT / 'requirements.txt'}",
            "--labels", f"sbrew=yes,sbrew-study={c['study']},sbrew-role=build", "--max-run-duration", "1800s", "--instance-termination-action", "DELETE"]
    gc(*args)
    try:
        t0, last = time.time(), ""
        while time.time() - t0 < 1500:
            time.sleep(15)
            st = guest_attrs(name, c["zone"], c["project"]).get("status", "")
            if st != last:
                log(f"build status: {st or '(starting)'}")
                last = st
            if st.startswith("FAILED"):
                out = gc("compute", "instances", "get-serial-port-output", name, "--zone", c["zone"], "--project", c["project"],
                         check=False).stdout
                die("image build failed: " + st + "\n--- serial console (tail) ---\n" + out[-2500:])
            if st == "BUILD_OK":
                break
        else:
            die("image build timed out")
        for _ in range(40):                                  # wait until the VM has powered itself off
            if vm_status(name, c["zone"], c["project"]) == "TERMINATED":
                break
            time.sleep(5)
        ver = guest_attrs(name, c["zone"], c["project"]).get("versions", "")
        log(f"creating image {img} from the boot disk")
        gc("compute", "images", "create", img, "--project", c["project"], "--source-disk", name, "--source-disk-zone", c["zone"],
           "--family", c["image_prefix"], "--labels", "sbrew=yes", "--description", ver[:200] or "sbrew environment")
        log(f"image ready: {img}  ({ver})")
    finally:
        delete_vm(name, c["zone"], c["project"])


# ------------------------------------------------------------------------------------------------------------------ run
SKIP_NAMES = {"__pycache__", ".pytest_cache", ".git", ".claude", "cloud_runs"}


def build_code_tar(dest: Path, with_raw: bool):
    """Tarball of the repository as the VM needs it. Shell scripts are converted to LF (a Windows checkout may have CRLF, which
    bash on Linux rejects); everything else is stored byte for byte. Trajectory-level results are left out (about 2 GB)."""
    top = ["model", "data", "docs", "results", "README.md", "requirements.txt", "LICENSE", "LICENSE-DATA", "CITATION.cff"]
    n = 0
    with tarfile.open(dest, "w:gz", compresslevel=6) as tf:
        for name in top:
            p = ROOT / name
            if not p.exists():
                continue
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
            for f in files:
                rel = f.relative_to(ROOT)
                if SKIP_NAMES & set(rel.parts) or f.suffix == ".pyc":
                    continue
                if rel.parts[:2] == ("results", "Raw_Simulation") and not with_raw:
                    continue
                arc = "code/" + rel.as_posix()
                if f.suffix == ".sh":
                    data = f.read_bytes().replace(b"\r\n", b"\n")
                    ti = tarfile.TarInfo(arc)
                    ti.size, ti.mode, ti.mtime = len(data), 0o755, int(f.stat().st_mtime)
                    tf.addfile(ti, io.BytesIO(data))
                else:
                    tf.add(f, arcname=arc)
                n += 1
    return n


def cmd_presets(c, a):
    for k, (cmd, doc) in PRESETS.items():
        print(f"  {k:<11} {doc}\n  {'':<11} $ {cmd}")


def cmd_run(c: dict, a):
    if a.preset:
        if a.preset not in PRESETS:
            die(f"unknown preset {a.preset!r}; see `presets`")
        cmd, label = PRESETS[a.preset][0], a.preset
    elif a.cmd:
        cmd, label = a.cmd, "custom"
    else:
        die("give a preset or --cmd")
    img = image_name(c)
    if gjson("compute", "images", "describe", img, "--project", c["project"], check=False) is None:
        die(f"environment image {img} not found. Run: python cloud/sbrew_cloud.py build-image")
    machine = a.machine or c["machine"]
    zone = a.zone or c["zone"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-{re.sub(r'[^a-z0-9]+', '-', label.lower()).strip('-')}-{machine}"
    vm = f"{c['study']}-{run_id}"[:62].rstrip("-")
    uri_code = f"gs://{c['bucket']}/code/{run_id}.tar.gz"
    uri_out = f"gs://{c['bucket']}/runs/{run_id}"
    timeout_s = int(float(a.timeout_h if a.timeout_h is not None else c["timeout_h"]) * 3600)
    log(f"run {run_id}: {machine} ({'Spot' if a.spot else 'on-demand'}), zone {zone}, account {c['account']}")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tarball = d / "code.tar.gz"
        n = build_code_tar(tarball, a.with_raw)
        log(f"packed {n} files, {tarball.stat().st_size / 1e6:.1f} MB; uploading")
        gc("storage", "cp", str(tarball), uri_code)
        (d / "cmd.txt").write_text(cmd + "\n", encoding="utf-8", newline="\n")
        meta = f"enable-guest-attributes=TRUE,sbrew-run-id={run_id},sbrew-code-uri={uri_code},sbrew-out-uri={uri_out},sbrew-timeout-s={timeout_s}"
        if a.procs:
            meta += f",sbrew-procs={a.procs}"
        args = ["compute", "instances", "create", vm, "--project", c["project"], "--zone", zone, "--machine-type", machine,
                "--image", img, "--image-project", c["project"], "--boot-disk-size", f"{c['boot_disk_gb']}GB",
                "--boot-disk-type", "pd-balanced", "--service-account", c["sa_email"],
                "--scopes", "https://www.googleapis.com/auth/devstorage.read_write",
                "--metadata", meta,
                "--metadata-from-file", f"startup-script={VM_DIR / 'run_job.sh'},sbrew-cmd={d / 'cmd.txt'}",
                "--labels", f"sbrew=yes,sbrew-study={c['study']},sbrew-role=job",
                "--max-run-duration", f"{timeout_s + 600}s", "--instance-termination-action", "DELETE"]
        if a.spot:
            args += ["--provisioning-model", "SPOT"]
        log(f"$ {cmd}")
        p = gc(*args, check=False)
        if p.returncode != 0:
            die("could not create the VM:\n" + (p.stderr or p.stdout)[-1800:])
    t0 = time.time()
    log(f"VM {vm} created; waiting (Ctrl+C stops waiting, the VM keeps running: `status`, `fetch {run_id}`, `cleanup`)")
    state, last_prog, done = "", "", False
    try:
        while True:
            time.sleep(20)
            ga = guest_attrs(vm, zone, c["project"])
            st = ga.get("status", "")
            if st != state:
                log(f"status: {st or 'booting'}")
                state = st
            prog = ga.get("progress", "")
            if prog and prog != last_prog:
                log(f"  {prog[-200:]}")
                last_prog = prog
            if st == "DONE" or st.startswith("FAILED"):
                done = True
                break
            vs = vm_status(vm, zone, c["project"])
            if vs in ("TERMINATED", "STOPPED", "GONE", "SUSPENDED") and not st.startswith(("DONE", "FAILED")):
                die(f"VM is {vs} without finishing the job (Spot preemption, timeout or a crash). Logs, if any: "
                    f"gs://{c['bucket']}/runs/{run_id}/")
    except KeyboardInterrupt:
        log(f"stopped waiting. The VM {vm} keeps running (it ends by itself). Later: python cloud/sbrew_cloud.py fetch {run_id}")
        return
    finally:
        if done:
            time.sleep(5)
            delete_vm(vm, zone, c["project"])
    mins = (time.time() - t0) / 60
    log(f"job finished ({state}) after {mins:.1f} min including VM start-up")
    if a.fetch:
        cmd_fetch(c, argparse.Namespace(run_id=run_id))
    if state != "DONE":
        sys.exit(2)


# ------------------------------------------------------------------------------------------------------ fetch / merge / etc
def cmd_fetch(c: dict, a):
    uri = f"gs://{c['bucket']}/runs/{a.run_id}"
    dest = LOCAL_RUNS / a.run_id
    dest.mkdir(parents=True, exist_ok=True)
    gc("storage", "cp", "-r", uri + "/*", str(dest) + os.sep)
    tar = dest / "results.tar"
    if tar.exists():
        with tarfile.open(tar) as tf:
            if hasattr(tarfile, "data_filter"):           # Python >= 3.11.4: refuse absolute paths and links
                tf.extractall(dest, filter="data")
            else:
                tf.extractall(dest)
        tar.unlink()
    meta = dest / "meta.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        log(f"{m['machine_type']} ({m['vcpus']} vCPU, {m['sbrew_processes']} workers): command ran {m['wall_seconds'] / 60:.1f} min, exit code {m['exit_code']}")
    nfiles = sum(1 for x in (dest / "results").rglob("*") if x.is_file()) if (dest / "results").exists() else 0
    log(f"downloaded to {dest} ({nfiles} result files; log: job.log). To copy them into results/: python cloud/sbrew_cloud.py merge {a.run_id}")


def cmd_merge(c: dict, a):
    src = LOCAL_RUNS / a.run_id / "results"
    if not src.exists():
        die(f"{src} does not exist (run `fetch {a.run_id}` first)")
    new, over = [], []
    for f in sorted(x for x in src.rglob("*") if x.is_file()):
        t = ROOT / "results" / f.relative_to(src)
        (over if t.exists() else new).append((f, t))
    print(f"{len(new)} new files, {len(over)} existing files would be overwritten")
    for f, t in over[:15]:
        print("  overwrite", t.relative_to(ROOT).as_posix())
    if not a.yes and input("Copy into results/? [y/N] ").strip().lower() != "y":
        return
    for f, t in new + over:
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
    log("merged")


def study_vms(c: dict) -> list:
    """VMs created by this tool for this study (label sbrew-study; a VM without that label belongs to every study)."""
    vms = gjson("compute", "instances", "list", "--project", c["project"], "--filter=labels.sbrew=yes") or []
    return [v for v in vms if (v.get("labels") or {}).get("sbrew-study", c["study"]) == c["study"]]


def cmd_status(c: dict, a):
    vms = study_vms(c)
    if not vms:
        print(f"no VMs of the study {c['study']}")
    for v in vms:
        zone = v["zone"].rsplit("/", 1)[-1]
        ga = guest_attrs(v["name"], zone, c["project"])
        print(f"{v['name']}  {v['status']}  {v['machineType'].rsplit('/', 1)[-1]}  created {v['creationTimestamp'][:19]}  "
              f"[{ga.get('status', '-')}] {ga.get('progress', '')[-100:]}")
    p = gc("storage", "ls", f"gs://{c['bucket']}/runs/", check=False)
    if p.returncode == 0:
        runs = [x.rstrip("/").rsplit("/", 1)[-1] for x in p.stdout.split() if x]
        print("runs in the bucket (latest 10):", ", ".join(runs[-10:]) or "-")


def cmd_cleanup(c: dict, a):
    vms = study_vms(c)
    for v in vms:
        zone = v["zone"].rsplit("/", 1)[-1]
        print("deleting", v["name"])
        gc("compute", "instances", "delete", v["name"], "--zone", zone, "--project", c["project"], check=False)
    if not vms:
        print("nothing to clean up")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="one-time: APIs, bucket, service account")
    b = sub.add_parser("build-image", help="build the environment image (Python 3.11.16 + pinned packages + Numba)")
    b.add_argument("--force", action="store_true")
    r = sub.add_parser("run", help="run a preset or a command on a VM")
    r.add_argument("preset", nargs="?", help="one of: " + ", ".join(PRESETS))
    r.add_argument("--cmd", help="any shell command, run in the repository root")
    r.add_argument("--machine", help="machine type (default %s)" % DEFAULTS["machine"])
    r.add_argument("--zone")
    r.add_argument("--spot", action="store_true", help="Spot VM (cheaper, may be preempted; needs quota)")
    r.add_argument("--procs", type=int, help="worker processes (default: number of vCPUs)")
    r.add_argument("--timeout-h", type=float, help="the VM stops after this many hours (default %s)" % DEFAULTS["timeout_h"])
    r.add_argument("--with-raw", action="store_true", help="also upload results/Raw_Simulation (about 2 GB)")
    r.add_argument("--no-fetch", dest="fetch", action="store_false", help="leave the results in Cloud Storage")
    f = sub.add_parser("fetch", help="download the results of a run to cloud_runs/<run id>/")
    f.add_argument("run_id")
    m = sub.add_parser("merge", help="copy a fetched run into results/")
    m.add_argument("run_id")
    m.add_argument("--yes", action="store_true")
    sub.add_parser("status", help="VMs and runs")
    sub.add_parser("cleanup", help="delete every VM of this study (see `study` in DEFAULTS)")
    sub.add_parser("presets", help="list the presets")
    a = ap.parse_args()
    c = load_cfg() if a.command != "presets" else {}
    dict(setup=cmd_setup, **{"build-image": cmd_build_image}, run=cmd_run, fetch=cmd_fetch, merge=cmd_merge, status=cmd_status,
         cleanup=cmd_cleanup, presets=cmd_presets)[a.command](c, a)


if __name__ == "__main__":
    main()
