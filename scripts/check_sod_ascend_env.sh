#!/usr/bin/env bash
set -uo pipefail

failures=0

check() {
    local description=$1
    shift
    if "$@" >/dev/null 2>&1; then
        printf '[OK]   %s\n' "$description"
    else
        printf '[FAIL] %s\n' "$description"
        failures=$((failures + 1))
    fi
}

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    set +u
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -u
elif [[ -f /usr/local/Ascend/cann-9.0.0/set_env.sh ]]; then
    # shellcheck disable=SC1091
    set +u
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    set -u
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    # shellcheck disable=SC1091
    set +u
    source /usr/local/Ascend/nnal/atb/set_env.sh
    set -u
fi

check 'npu-smi is available' command -v npu-smi
check 'all eight Ascend devices are healthy' bash -c \
    '[[ $(npu-smi info 2>/dev/null | rg -c "Ascend910[[:space:]]+\\| OK") -eq 8 ]]'

python3 - <<'PY'
import importlib
import sys

required = {
    "torch": "2.9.0",
    "torch_npu": "2.9.0",
    "vllm": "0.18.0",
    # Editable builds from a shallow release checkout may not expose
    # ``vllm_ascend.__version__`` (setuptools-scm falls back to a dev version).
    # Importability is the reliable runtime check; the paired vLLM version is
    # validated separately above.
    "vllm_ascend": None,
    "verl": None,
    "ray": None,
    "transformers": "5.3.0",
}
failed = False
for name, expected_prefix in required.items():
    try:
        module = importlib.import_module(name)
        version = str(getattr(module, "__version__", "installed"))
        matches = expected_prefix is None or version.startswith(expected_prefix)
        print(f"[{'OK' if matches else 'FAIL'}] {name} {version}")
        failed |= not matches
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        failed = True

try:
    import torch
    import torch_npu  # noqa: F401

    available = torch.npu.is_available()
    count = torch.npu.device_count() if available else 0
    print(f"[{'OK' if available and count == 8 else 'FAIL'}] torch NPU available={available}, count={count}")
    failed |= not available or count != 8
except Exception as exc:
    print(f"[FAIL] torch NPU probe: {type(exc).__name__}: {exc}")
    failed = True

sys.exit(1 if failed else 0)
PY
if [[ $? -ne 0 ]]; then
    failures=$((failures + 1))
fi

if [[ ${CHECK_SANDBOX:-0} == 1 ]]; then
    sandbox_url=${SOD_SANDBOX_URL:-http://127.0.0.1:8080/run_code}
    sandbox_no_proxy=${NO_PROXY:-127.0.0.1,localhost}
    check "SandboxFusion endpoint responds at $sandbox_url" curl --fail --silent --show-error \
        --noproxy "$sandbox_no_proxy" \
        --header 'Content-Type: application/json' \
        --data '{"compile_timeout":10,"run_timeout":10,"code":"print(6 * 7)","stdin":null,"memory_limit_MB":256,"language":"python","files":{},"fetch_files":[]}' \
        "$sandbox_url"
fi

if (( failures > 0 )); then
    printf '\nEnvironment check failed in %d area(s).\n' "$failures" >&2
    exit 1
fi
printf '\nSOD Ascend environment is ready.\n'
