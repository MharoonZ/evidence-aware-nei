"""Replaces one JSON file again and again with the pipeline's own atomic_write().
    python writer.py <file> <number of writes>
"""
import collections, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pipeline.store import atomic_write

target, writes = Path(sys.argv[1]), int(sys.argv[2])
payload = json.dumps({"stages": {f"P{i:02d}": {"status": "COMPLETED", "pad": "x" * 2000} for i in range(1, 12)}}).encode()
errors, ok, started = collections.Counter(), 0, time.time()
for _ in range(writes):
    try:
        atomic_write(target, payload)
        ok += 1
    except Exception as error:
        errors[f"{type(error).__name__}: {str(error)[:34]}"] += 1
    time.sleep(0.005)
print(f"writer: {ok} of {writes} writes succeeded in {time.time() - started:.1f} s; writer errors {dict(errors)}")
