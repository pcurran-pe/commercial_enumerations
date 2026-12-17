from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ingest_data

RAW_ROOT = ROOT / "data" / "raw"
WORKFLOW = ROOT / "workflows" / "process_raw_inputs.sh"


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class IngestDataTest(unittest.TestCase):
    def test_skip_remote_is_passed_to_feature_builder(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with mock.patch.object(
                ingest_data.features, "build_features", return_value=None
            ) as build_features:
                result = ingest_data.build_features_or_defer(
                    root / "reactants.tsv",
                    root / "features",
                    skip_remote=True,
                )

            self.assertIsNone(result)
            build_features.assert_called_once_with(
                root / "reactants.tsv",
                root / "features",
                skip_remote=True,
            )

    def test_skip_remote_reuses_existing_cfs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            features_dir = root / "features"
            features_dir.mkdir()
            cfs_path = features_dir / "reactants.atm_map.cfs"
            cfs_path.write_bytes(b"existing")
            with mock.patch.object(
                ingest_data.features,
                "build_features",
                return_value=cfs_path,
            ) as build_features:
                result = ingest_data.build_features_or_defer(
                    root / "reactants.tsv",
                    features_dir,
                    skip_remote=True,
                )

            self.assertEqual(result, cfs_path)
            build_features.assert_called_once()

    def test_versioned_features_only_uses_existing_provider_outputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = (Path(temporary_directory) / "enumerations").resolve()
            expected = []
            for provider in ("wuxi", "chemspace", "otava"):
                provider_root = output_root / provider / "202612"
                provider_root.mkdir(parents=True)
                reactants_path = provider_root / "reactants.tsv"
                reactants_path.write_text("synthon\tfeature_index\n", encoding="utf-8")
                expected.append((
                    reactants_path,
                    provider_root / "features",
                ))

            def completed(reactants_path, features_dir, **kwargs):
                del reactants_path, kwargs
                return features_dir / "reactants.atm_map.cfs"

            with mock.patch.object(
                ingest_data, "build_features_or_defer", side_effect=completed
            ) as build_features:
                result = ingest_data.process_versioned_features(
                    output_root,
                    output_version="202612",
                    skip_remote=True,
                )

            self.assertEqual(
                [(call.args[0], call.args[1]) for call in build_features.call_args_list],
                expected,
            )
            self.assertEqual(
                [provider for provider, _, _ in result],
                ["wuxi", "chemspace", "otava"],
            )

    def test_versioned_processing_reuses_completed_conversions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_root = root / "raw"
            output_root = root / "enumerations"
            (raw_root / "wuxi" / "202612" /
             "WuXi_Virtual_Library_Raw_Data").mkdir(parents=True)
            (raw_root / "chemspace").mkdir(parents=True)
            (raw_root / "chemspace" / "2026-01_Freedom.zip").write_bytes(b"")
            (raw_root / "otava" / "202612").mkdir(parents=True)
            for provider in ("wuxi", "chemspace", "otava"):
                provider_root = output_root / provider / "202612"
                provider_root.mkdir(parents=True)
                (provider_root / "reactants.tsv").write_text(
                    "synthon\tfeature_index\n", encoding="utf-8"
                )

            patches = (
                mock.patch.object(ingest_data.wuxi, "convert_part1"),
                mock.patch.object(ingest_data.wuxi, "convert_part2"),
                mock.patch.object(ingest_data.wuxi, "convert_part3"),
                mock.patch.object(ingest_data.chemspace, "convert"),
                mock.patch.object(ingest_data.otava, "convert"),
                mock.patch.object(ingest_data, "write_summary"),
                mock.patch.object(
                    ingest_data, "build_features_or_defer", return_value=None
                ),
            )
            active = [patch.start() for patch in patches]
            try:
                result = ingest_data.process_versioned(
                    raw_root,
                    output_root,
                    output_version="202612",
                    skip_remote=True,
                )
            finally:
                for patch in reversed(patches):
                    patch.stop()

            for converter in active[:5]:
                converter.assert_not_called()
            self.assertEqual(active[6].call_count, 3)
            self.assertEqual(
                [provider for provider, _, _ in result],
                ["wuxi", "chemspace", "otava"],
            )

    def test_discovers_provider_specific_versions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            raw_root = Path(temporary_directory) / "raw"
            (raw_root / "wuxi" / "202612" /
             "WuXi_Virtual_Library_Raw_Data").mkdir(parents=True)
            (raw_root / "otava" / "202612").mkdir(parents=True)
            (raw_root / "otava" / "202612" / "reaction.zip").write_bytes(b"")
            (raw_root / "chemspace").mkdir(parents=True)
            chemspace = raw_root / "chemspace" / "2026-01_Freedom_5 .zip"
            chemspace.write_bytes(b"")

            discovered = ingest_data.discover_versioned_inputs(raw_root)

            self.assertEqual(list(discovered["wuxi"]), ["202612"])
            self.assertEqual(list(discovered["otava"]), ["202612"])
            self.assertEqual(
                discovered["chemspace"], {"202601": [chemspace.resolve()]}
            )

    def test_chemspace_version_requires_valid_year_month(self):
        self.assertEqual(
            ingest_data.chemspace_archive_version("2026-01_Freedom.zip"),
            "202601",
        )
        self.assertIsNone(
            ingest_data.chemspace_archive_version("2026-13_Freedom.zip")
        )
        self.assertIsNone(
            ingest_data.chemspace_archive_version("Freedom.zip")
        )

    def test_processing_version_uses_valid_year_month(self):
        self.assertEqual(ingest_data.processing_version("202612"), "202612")
        with self.assertRaisesRegex(ValueError, "expected YYYYMM"):
            ingest_data.processing_version("202613")

    def test_ingests_all_raw_providers(self):
        if not (RAW_ROOT / "wuxi" / "WuXi_Virtual_Library_Raw_Data").is_dir():
            self.skipTest("Ignored WuXi raw data is not present")
        if not (RAW_ROOT / "otava").is_dir():
            self.skipTest("Ignored OTAVA raw data is not present")
        if not list((RAW_ROOT / "chemspace").glob("*.zip")):
            self.skipTest("Ignored Chemspace raw data is not present")

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "enumerations"
            environment = os.environ.copy()
            environment["PYTHON_BIN"] = sys.executable
            command = [
                str(WORKFLOW),
                "--raw-root",
                str(RAW_ROOT),
                "--outdir",
                str(output_root),
            ]
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                env=environment,
            )

            otava_config = output_root / "otava" / "YAT_R010_gapars.new"
            self.assertTrue(otava_config.is_file())
            self.assertIn("R1:\tYAT_R010\t", otava_config.read_text(encoding="utf-8"))
            self.assertIn(
                "r1:\treactants/Alk_ABC_code_2025_12_08.smi",
                otava_config.read_text(encoding="utf-8"),
            )
            self.assertTrue(
                (
                    output_root
                    / "otava"
                    / "reactants"
                    / "Alk_ABC_code_2025_12_08.smi"
                ).is_file()
            )
            self.assertTrue((output_root / "wuxi" / "WXE0001_gapars.new").is_file())
            self.assertTrue((output_root / "wuxi" / "WXE0074_gapars.new").is_file())
            self.assertTrue(
                (output_root / "chemspace" / "CSE_4aa_gapars.new").is_file()
            )
            reactant_index = read_tsv(output_root / "wuxi" / "reactants.tsv")
            self.assertEqual(
                list(reactant_index[0]),
                [
                    "smiles",
                    "synthon",
                    "feature_index",
                    "reactant_id",
                    "reactant_file",
                    "enumeration",
                    "reaction_id",
                    "reactant_position",
                    "core",
                ],
            )
            self.assertTrue(reactant_index)
            self.assertTrue(
                all(json.loads(row["enumeration"]) for row in reactant_index)
            )
            self.assertEqual(
                {
                    row["core"]
                    for row in reactant_index
                    if row["reactant_file"].startswith("reactants/WXVL_")
                },
                {"False"},
            )
            self.assertEqual(
                {
                    row["core"]
                    for row in reactant_index
                    if row["reactant_file"].startswith(
                        ("reactants/WXCD_", "reactants/WXDL_")
                    )
                },
                {"True"},
            )

            reactions = read_tsv(output_root / "reactions.tsv")
            self.assertIn("YAT_R010", {row["reaction_id"] for row in reactions})
            self.assertIn("WXRXN001", {row["reaction_id"] for row in reactions})

            manifest = read_tsv(output_root / "manifest.tsv")
            self.assertNotIn("source", manifest[0])
            library_counts = {
                library: sum(row["library"] == library for row in manifest)
                for library in ("WXVL", "WXCD", "WXDL", "YAT", "Freedom_5_2026-01")
            }
            self.assertEqual(
                library_counts,
                {
                    "WXVL": 9,
                    "WXCD": 11,
                    "WXDL": 54,
                    "YAT": 1,
                    "Freedom_5_2026-01": 123,
                },
            )
            otava_row = next(row for row in manifest if row["provider"] == "otava")
            self.assertEqual(otava_row["enumeration_id"], "YAT_R010")
            self.assertEqual(json.loads(otava_row["reaction_ids"]), [["YAT_R010"]])
            for row in manifest:
                reaction_sequences = json.loads(row["reaction_ids"])
                self.assertTrue(reaction_sequences)
                self.assertTrue(all(isinstance(sequence, list) for sequence in reaction_sequences))
                self.assertEqual(
                    len(reaction_sequences),
                    len({tuple(sequence) for sequence in reaction_sequences}),
                )
            self.assertRegex(otava_row["enumeration_size"], r"^\d\.\de\+\d{2}$")

            summary = read_tsv(output_root / "summary.tsv")
            self.assertEqual(
                list(summary[0]),
                [
                    "provider",
                    "reaction_count",
                    "enumeration_file_count",
                    "total_possible_molecules",
                ],
            )
            summary_by_provider = {row["provider"]: row for row in summary}
            self.assertEqual(summary_by_provider["wuxi"]["reaction_count"], "29")
            self.assertEqual(
                summary_by_provider["wuxi"]["enumeration_file_count"], "74"
            )
            self.assertEqual(summary_by_provider["otava"]["reaction_count"], "1")
            self.assertEqual(
                summary_by_provider["otava"]["enumeration_file_count"], "1"
            )
            self.assertEqual(
                summary_by_provider["chemspace"]["reaction_count"], "123"
            )
            self.assertEqual(
                summary_by_provider["chemspace"]["enumeration_file_count"], "123"
            )
            self.assertTrue(
                all(
                    row["total_possible_molecules"].count("e+") == 1
                    for row in summary
                )
            )

            registry_before = {
                name: (output_root / name).read_bytes()
                for name in ("manifest.tsv", "reactions.tsv", "summary.tsv")
            }
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                env=environment,
            )
            registry_after = {
                name: (output_root / name).read_bytes()
                for name in ("manifest.tsv", "reactions.tsv", "summary.tsv")
            }
            self.assertEqual(registry_before, registry_after)


if __name__ == "__main__":
    unittest.main()
