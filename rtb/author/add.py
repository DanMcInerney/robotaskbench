"""`rtb tasks add`: somebody's own case, checked and proven, put in `cases/custom/<id>/`, where any command finds it."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..core.case import load_case
from ..core.case_arg import CaseArg
from ..core.pairs import CUSTOM_CASES, require_attempt
from .audit import audit_case
from .prove import prove
from .see import see


def add_task(case_file: str | Path, *, root: str | Path = CUSTOM_CASES) -> dict[str, Any]:
    """Copies the case and every file it names. One of the same id is replaced, once the new one has passed."""
    arg = CaseArg.of(Path(case_file))
    case = load_case(arg.source)
    require_attempt(case)
    findings = audit_case(case)
    root = Path(root)
    said = {"id": case.id, "audit": findings}
    if wrong := [f["detail"] for f in findings if f["severity"] == "error"]:
        return {"ok": False, **said, "error": "; ".join(wrong)}
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".adding-") as part:
        staged = Path(part) / "new"
        name, files = arg.package()
        for rel, source in files.items():
            (staged / rel).parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if source.is_dir() else shutil.copy2)(source, staged / rel)
        proof = prove(staged / name, require_reference=False)
        if not proof.passed:
            return {"ok": False, **said, "error": "it isn't sound", "proof": proof.model_dump(mode="json")}
        proof.save((staged / name).with_name("proof.json"))
        if drawn := case.engine == "mujoco":
            see(staged / name, out_png=staged / "preview.png", view="sheet", width=960, height=720)
        if name != "case.yaml":
            (staged / "case.yaml").symlink_to(name)  # what the list of tasks looks for (rtb/core/pairs.py)
        dest = root / case.id
        if dest.exists():
            dest.rename(Path(part) / "old")
        staged.rename(dest)
    return {"ok": True, **said, "case": str(dest / name), "preview": str(dest / "preview.png") if drawn else None,
            "proof": str((dest / name).with_name("proof.json"))}
