"""Model prefetch imports visual modules from several threads at once; that must not deadlock."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Each thread imports a different visual module first, as the prefetch tasks do (qwen3-asr pulls
# florence_runtime, clip and paddleocr pull semantic, the detector pulls object_tracker).
SCRIPT = """
import threading
errors = []
def load(name):
    try:
        __import__(name)
    except Exception as exc:
        errors.append(f"{name}: {exc!r}")
names = [
    "ai_workers.modules.visual_v2.florence_runtime",
    "ai_workers.modules.visual_v2.semantic",
    "ai_workers.modules.visual_v2.object_tracker",
]
threads = [threading.Thread(target=load, args=(n,)) for n in names]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("ERRORS:", errors)
"""


def test_package_does_not_import_its_submodules():
    import ai_workers.modules.visual_v2 as package

    assert not hasattr(package, "SemanticAnalyzer")


def test_visual_modules_import_concurrently_in_a_fresh_interpreter():
    # A fresh interpreter, since this test process may already have imported the modules.
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "ERRORS: []" in out.stdout, out.stdout[-2000:]
