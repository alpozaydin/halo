"""Minimal, explicit macOS CPU-only test shim for Linux/CUDA/transformers-5.24 Halo imports.

IMPORTANT TRANSPARENCY NOTE:
This shim is used ONLY in local macOS CPU unit/integration tests where Linux-only packages
(`ray`, `triton`, `ruamel.yaml`, `ddgs`) and `transformers==5.24.1` are not installed.
It NEVER touches `halo/` source files and NEVER mocks Halo's actual environment, sandbox,
registry, config schema, trajectory tokenizer, or GRPO advantage implementations.

Every stubbed module/attribute is explicitly listed in `SHIMMED_COMPONENTS` so test reports
and `PILOT_READINESS.md` accurately distinguish locally shimmed imports from container-verified
`hopper-1.3.0` execution.
"""

from __future__ import annotations

import sys
import types
from typing import Any

SHIMMED_COMPONENTS: list[str] = []


def install_halo_cpu_shim() -> list[str]:
    """Install minimal stubs ONLY for missing Linux/v5.24 imports; idempotent."""
    global SHIMMED_COMPONENTS
    applied: list[str] = []

    # 1. transformers.integrations.hub_kernels.use_kernel_func_from_hub_with_fallback (added in transformers 5.24)
    try:
        import transformers.integrations.hub_kernels as hk

        if not hasattr(hk, "use_kernel_func_from_hub_with_fallback"):
            hk.use_kernel_func_from_hub_with_fallback = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
            applied.append("transformers.integrations.hub_kernels.use_kernel_func_from_hub_with_fallback")
    except Exception:
        pass

    # 1b. datasets < 4.x lacks Json / List aliases imported by halo.data.conversation
    try:
        import datasets as _ds

        if not hasattr(_ds, "Json"):
            _ds.Json = _ds.Value  # type: ignore[attr-defined]
            applied.append("datasets.Json (alias for datasets < 4.x)")
        if not hasattr(_ds, "List"):
            _ds.List = _ds.Sequence  # type: ignore[attr-defined]
            applied.append("datasets.List (alias for datasets < 4.x)")
    except Exception:
        pass

    # 2. Optional third-party Linux/cluster packages absent in local Mac Python
    def _ensure_module(name: str, attrs: dict[str, Any] | None = None) -> None:
        if name in sys.modules:
            return
        try:
            __import__(name)
            return
        except ImportError:
            pass
        mod = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        applied.append(name)

    _ensure_module("heterogeneity", {"register_device": lambda *a, **kw: None})
    _ensure_module(
        "transformers.integrations.heterogeneity",
        {"AmbiguousGlobalPerLayerAttributeError": type("AmbiguousGlobalPerLayerAttributeError", (Exception,), {})},
    )
    _ensure_module("ddgs", {"DDGS": object})

    # ruamel.yaml (only needed by halo config YAML comment-preserving loader)
    if "ruamel.yaml" not in sys.modules:
        try:
            import ruamel.yaml  # noqa: F401
        except ImportError:
            import yaml as pyyaml

            ruamel_pkg = types.ModuleType("ruamel")
            ruamel_yaml = types.ModuleType("ruamel.yaml")

            class _CompatYAML:
                def __init__(self, typ: str = "safe", pure: bool = True):
                    self.typ = typ

                def load(self, stream: Any) -> Any:
                    return pyyaml.safe_load(stream)

                def dump(self, data: Any, stream: Any = None) -> Any:
                    return pyyaml.safe_dump(data, stream)

            ruamel_yaml.YAML = _CompatYAML  # type: ignore[attr-defined]
            ruamel_pkg.yaml = ruamel_yaml  # type: ignore[attr-defined]
            sys.modules["ruamel"] = ruamel_pkg
            sys.modules["ruamel.yaml"] = ruamel_yaml
            applied.append("ruamel.yaml (pyyaml compat)")

    # ray + ray.exceptions (only needed by Ray rollout worker launcher; NOT used by LocalSubprocessSandbox)
    if "ray" not in sys.modules:
        try:
            import ray  # noqa: F401
        except ImportError:
            import cloudpickle as _real_cloudpickle

            ray_mod = types.ModuleType("ray")
            ray_exc = types.ModuleType("ray.exceptions")
            ray_exc.RayActorError = type("RayActorError", (Exception,), {})  # type: ignore[attr-defined]
            ray_exc.RayError = type("RayError", (Exception,), {})  # type: ignore[attr-defined]
            ray_mod.exceptions = ray_exc  # type: ignore[attr-defined]
            ray_mod.cloudpickle = _real_cloudpickle  # type: ignore[attr-defined]
            ray_mod.remote = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
            sys.modules["ray"] = ray_mod
            sys.modules["ray.exceptions"] = ray_exc
            applied.append("ray / ray.exceptions (backed by real cloudpickle)")

    # Linux-only Triton package (allows ALL real halo.* modules to import unmodified!)
    if "triton" not in sys.modules:
        try:
            import triton  # noqa: F401
        except ImportError:
            triton_mod = types.ModuleType("triton")
            triton_mod.__path__ = []  # type: ignore[attr-defined]
            triton_lang = types.ModuleType("triton.language")
            triton_lang.__path__ = []  # type: ignore[attr-defined]
            triton_extra = types.ModuleType("triton.language.extra")
            triton_extra.libdevice = types.SimpleNamespace()  # type: ignore[attr-defined]
            triton_lang.extra = triton_extra  # type: ignore[attr-defined]
            triton_rt = types.ModuleType("triton.runtime")
            triton_rt.__path__ = []  # type: ignore[attr-defined]
            triton_jit = types.ModuleType("triton.runtime.jit")
            triton_jit.JITFunction = object  # type: ignore[attr-defined]
            triton_mod.jit = lambda fn=None, *a, **kw: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
            triton_mod.autotune = lambda *a, **kw: (lambda f: f)  # type: ignore[attr-defined]
            triton_mod.Config = lambda *a, **kw: None  # type: ignore[attr-defined]
            triton_mod.cdiv = lambda x, y: (x + y - 1) // y  # type: ignore[attr-defined]
            triton_mod.language = triton_lang  # type: ignore[attr-defined]
            triton_mod.runtime = triton_rt  # type: ignore[attr-defined]
            triton_rt.jit = triton_jit  # type: ignore[attr-defined]
            triton_lang.constexpr = int  # type: ignore[attr-defined]
            sys.modules["triton"] = triton_mod
            sys.modules["triton.language"] = triton_lang
            sys.modules["triton.language.extra"] = triton_extra
            sys.modules["triton.runtime"] = triton_rt
            sys.modules["triton.runtime.jit"] = triton_jit
            applied.append("triton / triton.language.extra / triton.runtime.jit")

    # Transformers < 5.24 lacks `transformers.models.inkling2` imported lazily by halo.models.fp8_rollout
    try:
        import transformers.models.inkling2  # noqa: F401
    except ImportError:
        from typing import Literal

        fp8_mod = types.ModuleType("halo.models.fp8_rollout")
        fp8_mod.RolloutWeightPrecision = Literal["bf16", "fp8", "nvfp4"]  # type: ignore[attr-defined]
        sys.modules.setdefault("halo.models.fp8_rollout", fp8_mod)
        moe_bal = types.ModuleType("halo.models.moe.balancing")
        moe_bal.BalancingMode = Literal["none", "aux_loss", "bias_update"]  # type: ignore[attr-defined]
        sys.modules.setdefault("halo.models.moe.balancing", moe_bal)
        applied.append("halo.models.fp8_rollout / halo.models.moe.balancing (type aliases only)")

    SHIMMED_COMPONENTS = sorted(set(SHIMMED_COMPONENTS) | set(applied))
    return SHIMMED_COMPONENTS


def make_cpu_test_sandbox():
    """Return Halo's real LocalSubprocessSandbox on Linux, or an isolated macOS subprocess SandboxExecutor on Darwin."""
    import os
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    if hasattr(os, "pidfd_open"):
        from halo.environments.sandbox.local import LocalSubprocessSandbox

        return LocalSubprocessSandbox()

    from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor, SandboxSession
    from halo.environments.sandbox.results import SandboxResult

    if "darwin_subprocess_sandbox (replaces Linux pidfd_open LocalSubprocessSandbox on macOS)" not in SHIMMED_COMPONENTS:
        SHIMMED_COMPONENTS.append("darwin_subprocess_sandbox (replaces Linux pidfd_open LocalSubprocessSandbox on macOS)")

    class _DarwinSession(SandboxSession):
        def __init__(self) -> None:
            self._dir = Path(tempfile.mkdtemp(prefix="cardiolab_mac_sbx_"))

        def run(
            self,
            code: str,
            *,
            stdin: str = "",
            timeout: float = SANDBOX_DEFAULT_TIMEOUT,
            language: str = "python",
            files: dict[str, str] | None = None,
        ) -> SandboxResult:
            if files:
                refused = self.refused_auxiliary_file(files)
                if refused is not None:
                    return refused
                for k, v in files.items():
                    self.write_file(k, v)
            script_path = self._dir / "_run_step.py"
            script_path.write_text(code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    input=stdin,
                    cwd=str(self._dir),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return SandboxResult(stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)
            except subprocess.TimeoutExpired as exc:
                return SandboxResult(
                    stdout=exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                    stderr=exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                    timed_out=True,
                )
            except Exception as exc:
                return SandboxResult(error=f"darwin_sandbox_error: {exc}")

        def write_file(self, path: str, content: str) -> None:
            self.reject_unsafe_path(path)
            target = self._dir / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        def read_file(self, path: str) -> str | None:
            self.reject_unsafe_path(path)
            target = self._dir / path
            return target.read_text(encoding="utf-8") if target.exists() else None

        def list_files(self) -> list[str]:
            if not self._dir.exists():
                return []
            return sorted(str(p.relative_to(self._dir)) for p in self._dir.rglob("*") if p.is_file())

        def close(self) -> None:
            if self._dir.exists():
                shutil.rmtree(self._dir, ignore_errors=True)

    class _DarwinSubprocessSandbox(SandboxExecutor):
        def open_session(self) -> SandboxSession:
            return _DarwinSession()

    return _DarwinSubprocessSandbox()
