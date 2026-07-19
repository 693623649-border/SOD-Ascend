#!/usr/bin/env bash
# Build the CANN 9.0.0 / vLLM-Ascend 0.18 environment used by SOD-Ascend.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
UV_BIN=${UV_BIN:-uv}
PYTHON_VERSION=${PYTHON_VERSION:-3.11}
PYTHON_BIN=${PYTHON_BIN:-}
VENV_DIR=${VENV_DIR:-$REPO_ROOT/.venv}
# CANN 9's AscendC packer searches host objects with Python's recursive
# glob.  A hidden path component (for example `.deps`) is skipped by that
# glob and produces a misleading "There is no obj file" build failure.
DEPS_DIR=${DEPS_DIR:-$REPO_ROOT/external}
TORCH_NPU_VERSION=${TORCH_NPU_VERSION:-2.9.0.post2}
SOC_VERSION=${SOC_VERSION:-ascend910_9362}
MAX_JOBS=${MAX_JOBS:-64}

if ! command -v "$UV_BIN" >/dev/null 2>&1; then
    echo "uv is required. Install it first, for example: python3 -m pip install --user uv" >&2
    exit 2
fi

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    set +u
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -u
else
    echo "CANN environment script was not found under /usr/local/Ascend." >&2
    exit 2
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    # shellcheck disable=SC1091
    set +u
    source /usr/local/Ascend/nnal/atb/set_env.sh
    set -u
fi

if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    if [[ -n "$PYTHON_BIN" ]]; then
        "$UV_BIN" venv --python "$PYTHON_BIN" "$VENV_DIR"
    else
        "$UV_BIN" python install "$PYTHON_VERSION"
        "$UV_BIN" venv --python "$PYTHON_VERSION" "$VENV_DIR"
    fi
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

"$UV_BIN" pip install \
    torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0
if [[ -n ${TORCH_NPU_WHEEL:-} ]]; then
    "$UV_BIN" pip install "$TORCH_NPU_WHEEL"
else
    "$UV_BIN" pip install "torch-npu==$TORCH_NPU_VERSION"
fi
"$UV_BIN" pip install --no-deps triton-ascend==3.2.1 \
    --index-url https://triton-ascend.osinfra.cn/pypi/simple/ \
    --trusted-host triton-ascend.osinfra.cn

mkdir -p "$DEPS_DIR"
if [[ ! -d "$DEPS_DIR/vllm/.git" ]]; then
    git clone --depth 1 --branch v0.18.0 https://github.com/vllm-project/vllm.git "$DEPS_DIR/vllm"
fi
if [[ ! -d "$DEPS_DIR/vllm-ascend/.git" ]]; then
    git clone --depth 1 --branch releases/v0.18.0 \
        https://github.com/vllm-project/vllm-ascend.git "$DEPS_DIR/vllm-ascend"
    git -C "$DEPS_DIR/vllm-ascend" submodule update --init --recursive --depth 1
fi

# vLLM 0.18's generic build environment pins torch 2.10, while the matching
# vLLM-Ascend 0.18 release is built and tested with torch/torch-npu 2.9.  Keep
# build isolation disabled and install only the non-torch build prerequisites;
# otherwise pip silently replaces the Ascend-compatible runtime.
"$UV_BIN" pip install \
    'cmake>=3.26.1,<4' ninja 'packaging>=24.2' 'setuptools>=77.0.3,<81.0.0' \
    'setuptools-scm>=8' wheel 'jinja2>=3.1.6' regex build \
    'protobuf>=5.29.6,!=6.30.*,!=6.31.*,!=6.32.*,!=6.33.0.*,!=6.33.1.*,!=6.33.2.*,!=6.33.3.*,!=6.33.4.*'
VLLM_TARGET_DEVICE=empty "$UV_BIN" pip install --no-build-isolation --editable "$DEPS_DIR/vllm"

# Dependencies needed by vLLM-Ascend, excluding its older exact torch-npu pin.
"$UV_BIN" pip install \
    'cmake>=3.26,<4' decorator einops 'numpy<2.0.0' packaging pip pybind11 pyyaml regex scipy pandas psutil \
    'setuptools>=64' 'setuptools-scm>=8' wheel 'xgrammar>=0.1.30' \
    'compressed_tensors>=0.11.0' msgpack quart numba 'transformers==5.3.0' \
    'opencv-python-headless<=4.11.0.86'
PYTHONPATH= COMPILE_CUSTOM_KERNELS=1 MAX_JOBS=$MAX_JOBS SOC_VERSION=$SOC_VERSION \
    "$UV_BIN" pip install --no-build-isolation --no-deps --editable "$DEPS_DIR/vllm-ascend"

"$UV_BIN" pip install -r "$REPO_ROOT/requirements-npu.txt"
"$UV_BIN" pip install 'transformers==5.3.0' pytest pytest-asyncio
"$UV_BIN" pip install --no-deps --editable "$REPO_ROOT"

echo "Environment installed in $VENV_DIR"
echo "Activate it with: source $VENV_DIR/bin/activate"
