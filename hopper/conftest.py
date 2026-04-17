"""Pytest bootstrap for tree-attention tests on the cluster pod.

The AI4S pod image has some sys.path entry that shadows the stdlib `profile`
module, so when flash_attn's custom op later triggers `import torch._dynamo`
(which imports cProfile which imports profile), cProfile's init dies with:

    AttributeError: module 'profile' has no attribute 'run'

Same workaround as _build_and_verify_in_pod.sh: pre-populate sys.modules
with the stdlib profile loaded by its absolute filesystem path, so the
later `__import__('profile')` inside cProfile resolves correctly.

No-op if the stdlib profile already imports cleanly.
"""

import sys


def _force_stdlib_profile():
    try:
        import profile as _existing
        if hasattr(_existing, "run"):
            return
    except Exception:
        pass

    import importlib.util
    for p in ("/usr/lib/python3.12/profile.py", "/usr/lib/python3.11/profile.py"):
        try:
            spec = importlib.util.spec_from_file_location("profile", p)
            if spec is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules["profile"] = mod
            return
        except FileNotFoundError:
            continue


_force_stdlib_profile()
