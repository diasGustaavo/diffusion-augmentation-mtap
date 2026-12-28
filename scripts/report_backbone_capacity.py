"""Report measured pilot capacity; never treat pilot metrics as final results."""
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_publication_jobs import atomic_json

plan = Path("/home/guga/backbone_extension_plan")
outputs = Path("/mnt/a/backbone_extension_pilot_20261001")
rows = []
for state_path in sorted(outputs.glob("*/state.json")):
    state = json.loads(state_path.read_text())
    if state.get("status") != "completed":
        continue
    history = json.loads((state_path.parent / "history.json").read_text())
    rows.append({
        "job": state_path.parent.name,
        "backbone": state["parameters"]["backbone"],
        "checkpoint_gib": state["checkpoint_bytes"] / 1024**3,
        "gpu_peak_gib": state["gpu_peak_bytes"] / 1024**3,
        "elapsed_seconds": state["elapsed_seconds"],
        "epoch_seconds": [row["seconds"] for row in history],
        "cv_interpretation": state["cv_interpretation"],
    })
sizes = {}
for row in rows:
    sizes[row["backbone"]] = max(sizes.get(row["backbone"], 0), row["checkpoint_gib"])
free = {drive: shutil.disk_usage(Path("/mnt") / drive).free / 1024**3 for drive in ("a", "c", "d")}
estimate = sum(size * 180 for size in sizes.values())
report = {
    "completed_pilot_jobs": len(rows), "expected_pilot_jobs": 8,
    "pilot_results": rows, "free_gib_by_physical_volume": free,
    "estimated_weights_gib_540_folds": estimate if len(sizes) == 3 else None,
    "reserve_gib_per_physical_volume": 10,
    "aggregate_usable_gib_after_reserves": sum(max(0, value - 10) for value in free.values()),
    "full_campaign_ready": False,
    "pending": ["Complete all pilots and review numerical/memory behaviour",
                "Freeze final recipes using validation only",
                "Freeze and verify every cell and code/dependency hash",
                "Allocate explicit output paths and temporary-space margin per physical disk",
                "Calibrate training duration; three epochs are not a convergence study"],
}
atomic_json(plan / "capacity_report.json", report)
print(json.dumps(report, indent=2))
