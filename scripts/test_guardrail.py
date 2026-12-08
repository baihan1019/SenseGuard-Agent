"""Unit tests for SenseGuard-Agent anti-library-deletion & Footprint/LCSC guardrail."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.guardrail import (
    GuardrailRollbackError,
    parse_components,
    run_guarded_write,
    validate_existing_file,
)


class GuardrailTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sg_guardrail_test_"))
        self.backup_root = self.tmp_dir / ".backup"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _sample_json_project(self) -> Path:
        p = self.tmp_dir / "afe_schematic.json"
        payload = {
            "project": "SenseGuard_AFE",
            "components": [
                {
                    "designator": "U1",
                    "value": "LMV358IDR",
                    "footprint": "SOIC-8",
                    "lcsc": "C7972",
                },
                {
                    "designator": "R1",
                    "value": "18k",
                    "footprint": "R0603",
                    "lcsc": "C25809",
                },
                {
                    "designator": "C1",
                    "value": "1nF C0G",
                    "footprint": "C0603",
                    "lcsc": "C1588",
                },
            ],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def _sample_esch2_project(self) -> Path:
        p = self.tmp_dir / "page1.esch2"
        records = [
            {"type": "DOCHEAD", "version": "3.0", "docType": "SCH"},
            {
                "type": "COMPONENT",
                "id": "e1a2b3c4d5e60001",
                "x": 100,
                "y": 200,
                "rotation": 0,
                "isMirror": False,
                "zIndex": 1,
                "partId": "-1",
                "attrs": {
                    "DeviceName": "LMV358IDR",
                    "FootprintName": "SOIC-8",
                    "SymbolName": "LMV358",
                },
            },
            {
                "type": "ATTR",
                "id": "a100000000000001",
                "parentId": "e1a2b3c4d5e60001",
                "key": "Designator",
                "value": "U1",
                "zIndex": 2,
            },
            {
                "type": "ATTR",
                "id": "a100000000000002",
                "parentId": "e1a2b3c4d5e60001",
                "key": "Footprint",
                "value": "SOIC-8",
                "zIndex": 2,
            },
            {
                "type": "ATTR",
                "id": "a100000000000003",
                "parentId": "e1a2b3c4d5e60001",
                "key": "LCSC",
                "value": "C7972",
                "zIndex": 2,
            },
            {
                "type": "COMPONENT",
                "id": "e1a2b3c4d5e60002",
                "x": 300,
                "y": 200,
                "rotation": 0,
                "isMirror": False,
                "zIndex": 1,
                "partId": "-1",
                "attrs": {
                    "DeviceName": "0603WAF1000T5E",
                    "FootprintName": "R0603",
                    "SymbolName": "RES_0603",
                },
            },
            {
                "type": "ATTR",
                "id": "a100000000000004",
                "parentId": "e1a2b3c4d5e60002",
                "key": "Designator",
                "value": "R_ISO",
                "zIndex": 2,
            },
            {
                "type": "ATTR",
                "id": "a100000000000005",
                "parentId": "e1a2b3c4d5e60002",
                "key": "Footprint",
                "value": "R0603",
                "zIndex": 2,
            },
            {
                "type": "ATTR",
                "id": "a100000000000006",
                "parentId": "e1a2b3c4d5e60002",
                "key": "Supplier Part",
                "value": "C22775",
                "zIndex": 2,
            },
        ]
        p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        return p

    def test_valid_update_preserves_attributes_and_creates_backup(self) -> None:
        target = self._sample_json_project()

        def update_r1_value(path: Path) -> None:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["components"][1]["value"] = "20k"
            data["components"][1]["lcsc"] = "C4184"
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        report = run_guarded_write(
            target, update_r1_value, backup_root=self.backup_root, base_dir=self.tmp_dir
        )
        self.assertTrue(report["ok"])
        backup_dir = Path(report["backup_dir"])
        self.assertTrue(backup_dir.exists())
        self.assertTrue((backup_dir / "afe_schematic.json").exists())
        updated = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(updated["components"][1]["value"], "20k")
        print(f"[PASS] Valid update preserved all footprints/LCSC; backup={backup_dir}")

    def test_ai_deletes_footprint_triggers_rollback_json(self) -> None:
        target = self._sample_json_project()
        original_bytes = target.read_bytes()

        def destructive_ai_mutation(path: Path) -> None:
            data = json.loads(path.read_text(encoding="utf-8"))
            # Simulate destructive AI overwriting U1 Footprint to empty string
            data["components"][0]["footprint"] = ""
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        with self.assertRaises(GuardrailRollbackError) as ctx:
            run_guarded_write(
                target,
                destructive_ai_mutation,
                backup_root=self.backup_root,
                base_dir=self.tmp_dir,
            )

        err = ctx.exception
        self.assertTrue(any("U1" in v and "Footprint" in v for v in err.violations))
        self.assertEqual(target.read_bytes(), original_bytes)
        self.assertTrue(err.backup_dir.exists())
        print(f"[PASS] Guardrail caught U1 empty Footprint and rolled back byte-for-byte:\n{err}")

    def test_ai_clears_lcsc_triggers_rollback_esch2(self) -> None:
        target = self._sample_esch2_project()
        original_bytes = target.read_bytes()

        def ai_wipes_lcsc_in_esch2(path: Path) -> None:
            lines = path.read_text(encoding="utf-8").splitlines()
            mutated = []
            for line in lines:
                rec = json.loads(line)
                if rec.get("id") == "a100000000000006":
                    rec["value"] = ""  # Wipe R_ISO Supplier Part (LCSC)
                mutated.append(json.dumps(rec))
            path.write_text("\n".join(mutated) + "\n", encoding="utf-8")

        with self.assertRaises(GuardrailRollbackError) as ctx:
            run_guarded_write(
                target,
                ai_wipes_lcsc_in_esch2,
                backup_root=self.backup_root,
                base_dir=self.tmp_dir,
            )

        err = ctx.exception
        self.assertTrue(any("R_ISO" in v and "LCSC" in v for v in err.violations))
        self.assertEqual(target.read_bytes(), original_bytes)
        parsed_after = parse_components(target)
        r_iso = next(c for c in parsed_after if c["designator"] == "R_ISO")
        self.assertEqual(r_iso["lcsc"], "C22775")
        self.assertEqual(r_iso["footprint"], "R0603")
        print(f"[PASS] Guardrail caught R_ISO wiped LCSC in .esch2 and restored {r_iso}:\n{err}")

    def test_csv_bom_missing_footprint_or_lcsc_rejected(self) -> None:
        bom_path = self.tmp_dir / "bad_bom.csv"
        bom_path.write_text(
            "Designator,Comment,Footprint,LCSC\n"
            "U1,LMV358IDR,SOIC-8,C7972\n"
            "C_FILT,1nF C0G,,C1588\n"
            "R_ISO,100R,R0603,INVALID_ID\n",
            encoding="utf-8",
        )
        res = validate_existing_file(bom_path)
        self.assertFalse(res["ok"])
        self.assertEqual(len(res["violations"]), 2)
        print(f"[PASS] CSV BOM validator rejected bad rows: {res['violations']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
