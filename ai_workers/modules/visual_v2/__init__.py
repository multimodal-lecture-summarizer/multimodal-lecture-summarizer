"""Visual modules package (v2).

Import submodules directly (e.g. `from ai_workers.modules.visual_v2.semantic import SemanticAnalyzer`).
The package imports nothing itself: re-exporting submodules here made every submodule import run
this file first, and model prefetch threads importing semantic and florence_runtime at the same time
then deadlocked on the package (_DeadlockError, then "cannot import name" in the other threads).
"""
