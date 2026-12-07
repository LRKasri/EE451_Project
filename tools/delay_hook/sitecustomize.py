"""Host-delay dial for the vLLM engine (used only when this directory is on PYTHONPATH).

With PARAQA_STEP_DELAY_MS=d > 0, every call of vLLM's GPUModelRunner.execute_model first
busy-waits d milliseconds on the CPU. Kernels, CUDA graphs, compilation and scheduling are
untouched: the only change is more host time per engine iteration, i.e. a larger host floor.
The patch is applied when the module is imported, in whichever process imports it (vLLM's
engine-core process), and announces itself on stderr.
"""
import importlib.abc
import importlib.util
import os
import sys
import time

_DELAY_MS = float(os.environ.get("PARAQA_STEP_DELAY_MS", "0") or 0)
_TARGET = "vllm.v1.worker.gpu.model_runner"


class _DelayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        original_exec = spec.loader.exec_module

        def exec_module(module):
            original_exec(module)
            cls = module.GPUModelRunner
            inner = cls.execute_model
            delay_s = _DELAY_MS / 1e3

            def execute_model(self, *args, **kwargs):
                end = time.perf_counter() + delay_s
                while time.perf_counter() < end:
                    pass
                return inner(self, *args, **kwargs)

            cls.execute_model = execute_model
            print(f"[delay-hook] GPUModelRunner.execute_model +{_DELAY_MS:g} ms busy-wait (pid {os.getpid()})",
                  file=sys.stderr, flush=True)

        spec.loader.exec_module = exec_module
        return spec


if _DELAY_MS > 0:
    sys.meta_path.insert(0, _DelayFinder())
