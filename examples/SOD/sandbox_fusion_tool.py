# Copyright 2026 The SOD-Ascend Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""SandboxFusion-backed Python tool used by SOD multi-turn rollouts."""

import os
import re

from verl.tools.function_tool import function_tool
from verl.utils.reward_score.sandbox_fusion.utils import call_sandbox_api

_CODE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "code_interpreter",
        "description": "Execute Python code in an isolated sandbox and return stdout and stderr.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python code to execute."}},
            "required": ["code"],
        },
    },
}


def _strip_python_fence(code: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else code


@function_tool("code_interpreter", schema=_CODE_SCHEMA)
def code_interpreter(code: str) -> str:
    """Execute Python code with SandboxFusion.

    Args:
        code: Python source code to execute.

    Returns:
        The combined standard output and standard error from the sandbox.
    """
    sandbox_url = os.environ.get("SOD_SANDBOX_URL", "http://127.0.0.1:8080/run_code")
    timeout = int(os.environ.get("SOD_SANDBOX_TIMEOUT", "60"))
    memory_limit_mb = int(os.environ.get("SOD_SANDBOX_MEMORY_MB", "2048"))
    response, error = call_sandbox_api(
        sandbox_fusion_url=sandbox_url,
        code=_strip_python_fence(str(code)),
        stdin=None,
        compile_timeout=timeout,
        run_timeout=timeout,
        memory_limit_mb=memory_limit_mb,
        language="python",
    )
    if error:
        return f"SandboxError: {error}"
    if not response:
        return "SandboxError: empty response"

    compile_result = response.get("compile_result") or {}
    run_result = response.get("run_result") or {}
    output = "".join(
        str(part)
        for part in (
            compile_result.get("stderr", ""),
            run_result.get("stdout", ""),
            run_result.get("stderr", ""),
        )
        if part
    )
    if output:
        return output
    status = run_result.get("status") or response.get("status") or "unknown"
    return f"Sandbox finished with status: {status}"
