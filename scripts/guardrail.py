"""Anti-library-deletion and footprint/LCSC integrity guardrail for SenseGuard-Agent.

Every read/write operation against JLCEDA Pro schematics, netlists, JSON project
files, or BOM exports MUST execute inside a ``GuardedTransaction`` or via
``run_guarded_write``. Original files are automatically snapshotted into
``.backup/<timestamp>/`` before mutation, and any missing or cleared
``Footprint`` or ``LCSC`` attribute triggers an immediate byte-for-byte
rollback and raises ``GuardrailRollbackError``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

logger = logging.getLogger("senseguard.guardrail")

INVALID_VALUES = {"", "none", "null", "n/a", "na", "tbd", "unknown", "-"}
LCSC_PATTERN = re.compile(r"^C\d{4,}$", re.IGNORECASE)
SUPPORTED_COMPONENT_EXTS = {".esch2", ".json", ".csv", ".cir", ".net"}


class GuardrailRollbackError(RuntimeError):
    """Raised when a guarded EDA operation violates Footprint/LCSC integrity."""

    def __init__(
        self,
        message: str,
        violations: Sequence[str],
        backup_dir: Path,
        restored_files: Sequence[Path],
    ) -> None:
        super().__init__(message)
        self.violations = list(violations)
        self.backup_dir = backup_dir
        self.restored_files = list(restored_files)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_footprint(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    return s.lower() not in INVALID_VALUES and len(s) >= 2


def _is_valid_lcsc(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    if s.lower() in INVALID_VALUES:
        return False
    return bool(LCSC_PATTERN.match(s))


def _relative_backup_subpath(target: Path, base_dir: Path | None) -> Path:
    resolved = target.resolve()
    if base_dir is not None:
        try:
            return resolved.relative_to(base_dir.resolve())
        except ValueError:
            pass
    # Fallback: anchor under drive-free relative structure
    parts = [p for p in resolved.parts if ":" not in p and p not in ("\\", "/")]
    return Path(*parts[-3:]) if parts else Path(target.name)


def backup_files(
    paths: Iterable[str | Path],
    backup_root: str | Path = ".backup",
    base_dir: str | Path | None = None,
) -> tuple[Path, dict[Path, tuple[Path, str]]]:
    """Snapshot existing files into ``<backup_root>/<timestamp>/``.

    Returns ``(backup_dir, manifest)`` where ``manifest`` maps each resolved
    original file path to ``(backup_copy_path, original_sha256)``.
    """
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = Path(backup_root) / ts
    backup_dir.mkdir(parents=True, exist_ok=True)
    base = Path(base_dir) if base_dir is not None else None

    manifest: dict[Path, tuple[Path, str]] = {}
    for raw_path in paths:
        src = Path(raw_path).resolve()
        if not src.exists():
            continue
        if src.is_dir():
            for child in src.rglob("*"):
                if child.is_file():
                    rel = _relative_backup_subpath(child, base)
                    dst = backup_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(child, dst)
                    manifest[child] = (dst, _sha256(child))
        else:
            rel = _relative_backup_subpath(src, base)
            dst = backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            manifest[src] = (dst, _sha256(src))

    return backup_dir, manifest


def _parse_esch2(path: Path) -> list[dict[str, str]]:
    """Parse JLCEDA Pro .esch2 JSON-lines record stream (TMSchComponent + TSchAttr)."""
    components_by_id: dict[str, dict[str, Any]] = {}
    attrs_by_parent: dict[str, dict[str, str]] = {}

    text = path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc

        if not isinstance(rec, dict):
            continue
        rec_type = rec.get("type")
        if rec_type == "COMPONENT":
            comp_id = str(rec.get("id", "")).strip()
            attrs = rec.get("attrs") or {}
            if isinstance(attrs, str):
                try:
                    attrs = json.loads(attrs)
                except json.JSONDecodeError:
                    attrs = {}
            fp_from_attrs = ""
            if isinstance(attrs, dict):
                fp_from_attrs = str(attrs.get("FootprintName") or "").strip()
                if not fp_from_attrs and attrs.get("Footprints"):
                    fps = attrs.get("Footprints")
                    if isinstance(fps, str):
                        try:
                            fps = json.loads(fps)
                        except json.JSONDecodeError:
                            fps = None
                    if isinstance(fps, dict):
                        fp_from_attrs = str(fps.get("name") or fps.get("Footprint") or "").strip()
                    elif isinstance(fps, list) and fps:
                        fp_from_attrs = str(fps[0]).strip()
            components_by_id[comp_id] = {
                "id": comp_id,
                "designator": str(rec.get("designator") or "").strip(),
                "footprint_attr_obj": fp_from_attrs,
                "lcsc_attr_obj": str(attrs.get("LCSC") or attrs.get("Supplier Part") or "").strip()
                if isinstance(attrs, dict)
                else "",
            }
        elif rec_type == "ATTR":
            parent_id = str(rec.get("parentId", "")).strip()
            key = str(rec.get("key", "")).strip()
            val = "" if rec.get("value") is None else str(rec.get("value")).strip()
            if parent_id and key:
                attrs_by_parent.setdefault(parent_id, {})[key] = val

    results: list[dict[str, str]] = []
    for comp_id, comp in components_by_id.items():
        linked = attrs_by_parent.get(comp_id, {})
        designator = linked.get("Designator") or comp["designator"] or comp_id
        # Explicit ATTR "Footprint" takes precedence if present (catches cleared ATTR),
        # otherwise fall back to component attrs.FootprintName.
        if "Footprint" in linked:
            footprint = linked["Footprint"]
        else:
            footprint = comp["footprint_attr_obj"]

        lcsc = ""
        for key_name in ("LCSC", "LCSC Part", "Supplier Part"):
            if key_name in linked:
                lcsc = linked[key_name]
                break
        if not lcsc:
            lcsc = comp["lcsc_attr_obj"]

        results.append(
            {
                "designator": designator,
                "footprint": footprint,
                "lcsc": lcsc,
                "source_id": comp_id,
            }
        )
    return results


def _parse_json(path: Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "components" in data:
        raw_list = data["components"]
    elif isinstance(data, list):
        raw_list = data
    else:
        return []

    results: list[dict[str, str]] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            continue
        designator = str(
            item.get("designator")
            or item.get("Designator")
            or item.get("refdes")
            or f"COMP_{idx}"
        ).strip()
        footprint = item.get("footprint")
        if footprint is None:
            footprint = item.get("Footprint")
        lcsc = None
        for k in ("lcsc", "LCSC", "lcsc_part", "LCSC Part", "supplier_part", "Supplier Part"):
            if k in item:
                lcsc = item[k]
                break
        results.append(
            {
                "designator": designator,
                "footprint": "" if footprint is None else str(footprint).strip(),
                "lcsc": "" if lcsc is None else str(lcsc).strip(),
            }
        )
    return results


def _parse_csv(path: Path) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            norm = {str(k).strip().lower(): ("" if v is None else str(v).strip()) for k, v in row.items() if k}
            designator = norm.get("designator") or norm.get("refdes") or f"ROW_{idx + 1}"
            footprint = norm.get("footprint") or ""
            lcsc = (
                norm.get("lcsc")
                or norm.get("lcsc part")
                or norm.get("supplier part")
                or norm.get("lcsc_part")
                or ""
            )
            results.append(
                {
                    "designator": designator,
                    "footprint": footprint,
                    "lcsc": lcsc,
                }
            )
    return results


def _parse_netlist(path: Path) -> list[dict[str, str]]:
    comp_re = re.compile(r"^\*\s*@COMP\s+(.*)$", re.IGNORECASE)
    kv_re = re.compile(r"(\w+)=([^\s]+)")
    results: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = comp_re.match(line.strip())
        if not m:
            continue
        kv = {k.lower(): v.strip("\"'") for k, v in kv_re.findall(m.group(1))}
        results.append(
            {
                "designator": kv.get("designator", ""),
                "footprint": kv.get("footprint", ""),
                "lcsc": kv.get("lcsc", ""),
            }
        )
    return results


def parse_components(file_path: str | Path) -> list[dict[str, str]]:
    """Extract component ``designator``, ``footprint``, and ``lcsc`` from EDA artifacts."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Component file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".esch2":
        return _parse_esch2(path)
    if ext == ".json":
        return _parse_json(path)
    if ext == ".csv":
        return _parse_csv(path)
    if ext in (".cir", ".net"):
        return _parse_netlist(path)
    raise ValueError(f"Unsupported EDA file extension for guardrail parsing: {ext}")


def validate_components(
    components: Sequence[dict[str, str]],
    previous_components: Sequence[dict[str, str]] | None = None,
    file_label: str = "",
) -> list[str]:
    """Validate that every component preserves non-empty valid Footprint and LCSC IDs."""
    violations: list[str] = []
    prefix = f"[{file_label}] " if file_label else ""

    if previous_components is not None and len(previous_components) > 0 and len(components) == 0:
        violations.append(
            f"{prefix}All {len(previous_components)} components vanished after mutation (library deletion detected)."
        )
        return violations

    current_by_des: dict[str, dict[str, str]] = {}
    for comp in components:
        des = comp.get("designator") or "<UNKNOWN>"
        fp = comp.get("footprint", "")
        lcsc = comp.get("lcsc", "")
        current_by_des[des] = comp

        if not _is_valid_footprint(fp):
            violations.append(
                f"{prefix}Component '{des}' has missing or invalid Footprint: {fp!r}"
            )
        if not _is_valid_lcsc(lcsc):
            violations.append(
                f"{prefix}Component '{des}' has missing or invalid LCSC ID: {lcsc!r}"
            )

    if previous_components is not None:
        for prev in previous_components:
            des = prev.get("designator")
            if des and des not in current_by_des:
                violations.append(
                    f"{prefix}Previously existing component '{des}' was deleted during write."
                )

    return violations


class GuardedTransaction:
    """Context manager guaranteeing backup + Footprint/LCSC integrity + auto-rollback."""

    def __init__(
        self,
        paths: Sequence[str | Path] | str | Path,
        backup_root: str | Path = ".backup",
        base_dir: str | Path | None = None,
        require_non_empty: bool = True,
    ) -> None:
        if isinstance(paths, (str, Path)):
            self.paths = [Path(paths)]
        else:
            self.paths = [Path(p) for p in paths]
        self.backup_root = Path(backup_root)
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.require_non_empty = require_non_empty
        self.backup_dir: Path | None = None
        self.manifest: dict[Path, tuple[Path, str]] = {}
        self.previous_components: dict[Path, list[dict[str, str]]] = {}
        self.pre_existing: set[Path] = set()
        self.validated_summary: dict[str, int] = {}

    def __enter__(self) -> "GuardedTransaction":
        self.backup_dir, self.manifest = backup_files(
            self.paths, backup_root=self.backup_root, base_dir=self.base_dir
        )
        for p in self.paths:
            rp = p.resolve()
            if rp.exists() and rp.is_file():
                self.pre_existing.add(rp)
                if rp.suffix.lower() in SUPPORTED_COMPONENT_EXTS:
                    self.previous_components[rp] = parse_components(rp)
        logger.info(
            "Guardrail backup created at %s (%d file(s) snapshotted)",
            self.backup_dir,
            len(self.manifest),
        )
        return self

    def _rollback(self) -> list[Path]:
        restored: list[Path] = []
        for orig_path, (backup_copy, orig_hash) in self.manifest.items():
            orig_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup_copy, orig_path)
            if _sha256(orig_path) != orig_hash:
                raise RuntimeError(f"Rollback checksum mismatch for {orig_path}")
            restored.append(orig_path)

        # Clean up newly created files that did not exist prior to the failed transaction
        for p in self.paths:
            rp = p.resolve()
            if rp not in self.pre_existing and rp.exists() and rp.is_file():
                rp.unlink()
        return restored

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        assert self.backup_dir is not None
        if exc_type is not None:
            restored = self._rollback()
            if isinstance(exc_val, GuardrailRollbackError):
                return False
            raise GuardrailRollbackError(
                f"Guardrail rolled back due to exception during EDA write: {exc_val}",
                violations=[str(exc_val)],
                backup_dir=self.backup_dir,
                restored_files=restored,
            ) from exc_val

        all_violations: list[str] = []
        summary: dict[str, int] = {}
        for p in self.paths:
            rp = p.resolve()
            if rp.suffix.lower() not in SUPPORTED_COMPONENT_EXTS:
                continue
            if not rp.exists():
                if rp in self.pre_existing:
                    all_violations.append(f"[{p.name}] Target file was deleted during operation.")
                continue
            try:
                comps = parse_components(rp)
            except Exception as parse_exc:
                all_violations.append(f"[{p.name}] Parse failure after write: {parse_exc}")
                continue
            if self.require_non_empty and len(comps) == 0:
                all_violations.append(f"[{p.name}] Parsed 0 components after write.")
                continue
            prev = self.previous_components.get(rp)
            all_violations.extend(
                validate_components(comps, previous_components=prev, file_label=p.name)
            )
            summary[p.name] = len(comps)

        if all_violations:
            restored = self._rollback()
            msg = (
                f"GUARDRAIL VIOLATION: {len(all_violations)} integrity error(s) detected; "
                f"automatically rolled back {len(restored)} file(s) from {self.backup_dir}.\n"
                + "\n".join(f"  - {v}" for v in all_violations)
            )
            logger.error(msg)
            raise GuardrailRollbackError(
                msg,
                violations=all_violations,
                backup_dir=self.backup_dir,
                restored_files=restored,
            )

        self.validated_summary = summary
        logger.info("Guardrail validation PASSED: %s", summary)
        return False


def run_guarded_write(
    target_path: str | Path,
    mutator_fn: Callable[[Path], Any],
    backup_root: str | Path = ".backup",
    base_dir: str | Path | None = None,
    require_non_empty: bool = True,
) -> dict[str, Any]:
    """Execute ``mutator_fn(path)`` inside a backup-and-rollback transaction."""
    path = Path(target_path)
    with GuardedTransaction(
        [path],
        backup_root=backup_root,
        base_dir=base_dir,
        require_non_empty=require_non_empty,
    ) as txn:
        result = mutator_fn(path)
    return {
        "ok": True,
        "backup_dir": str(txn.backup_dir),
        "validated_components": txn.validated_summary,
        "result": result,
    }


def validate_existing_file(file_path: str | Path) -> dict[str, Any]:
    """Standalone read-only validation helper for CLI/CI checks."""
    p = Path(file_path)
    comps = parse_components(p)
    violations = validate_components(comps, file_label=p.name)
    return {
        "ok": len(violations) == 0 and len(comps) > 0,
        "file": str(p),
        "component_count": len(comps),
        "violations": violations,
    }
