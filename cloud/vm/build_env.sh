#!/bin/bash
# Author: Ketney Otto
# Startup script of the TEMPORARY VM that builds the environment image ("golden image") used by the job VMs:
# Debian 12 + CPython (exact version) + a virtual environment with the pinned requirements of the repository and Numba.
# Started by `python cloud/sbrew_cloud.py build-image`; it reads requirements.txt and the Python version from the instance
# metadata, reports its state in the guest attribute sbrew/status and powers the VM off when finished.
set -uo pipefail
MDURL=http://metadata.google.internal/computeMetadata/v1/instance
md() { curl -fsS -H 'Metadata-Flavor: Google' "$MDURL/attributes/$1"; }
ga() { curl -fsS -X PUT -H 'Metadata-Flavor: Google' --data "$2" "$MDURL/guest-attributes/sbrew/$1" >/dev/null 2>&1 || true; }
fail() { echo "BUILD FAILED: $*" >&2; ga status "FAILED: $*"; exit 1; }

[ -f /var/lib/sbrew-build-done ] && exit 0          # a reboot must not rebuild
export DEBIAN_FRONTEND=noninteractive
ga status BUILDING
set -x

apt-get update -y                                                   || fail "apt-get update"
apt-get install -y --no-install-recommends ca-certificates curl git tar gzip procps rsync \
                                                                    || fail "apt-get install"
command -v gcloud >/dev/null                                        || fail "gcloud is not installed on the base image"

PYV=$(md sbrew-python-version || echo 3.11.16)
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh \
                                                                    || fail "uv install"
export UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy
uv python install "$PYV"                                            || fail "python $PYV is not available"
uv venv /opt/sbrew-venv --python "$PYV"                             || fail "venv"

# requirements.txt of the repository; the two optional Numba lines are commented out there and are enabled here
md requirements | sed 's/\r$//' > /tmp/requirements.txt
sed -i -E 's/^# *(numba==|llvmlite==)/\1/' /tmp/requirements.txt
grep -E '^(numba|llvmlite)==' /tmp/requirements.txt >/dev/null     || fail "no numba pin found in requirements.txt"
uv pip install --python /opt/sbrew-venv/bin/python -r /tmp/requirements.txt \
                                                                    || fail "pip install"

VERS=$(/opt/sbrew-venv/bin/python - <<'EOF'
import sys, numpy, pandas, scipy, numba, pyarrow, yaml
print("python", sys.version.split()[0], "numpy", numpy.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__,
      "numba", numba.__version__, "pyarrow", pyarrow.__version__)
EOF
) || fail "import check"
echo "$VERS"

apt-get clean; rm -rf /var/lib/apt/lists/* /root/.cache /tmp/requirements.txt
echo "$VERS" > /opt/sbrew-env-versions.txt
touch /var/lib/sbrew-build-done
ga versions "$VERS"
ga status BUILD_OK
sync
poweroff
