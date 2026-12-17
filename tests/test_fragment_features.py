from __future__ import annotations

import csv
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fragment import features


class FragmentFeaturesTest(unittest.TestCase):
    def test_skip_remote_defers_only_cfs_and_builds_local_features(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reactants = root / "reactants.tsv"
            reactants.write_text(
                "synthon\tfeature_index\nC[*:1]\t0\n", encoding="utf-8"
            )
            def fake_arthor(smiles_path, atfp_path, jobs, arthor_dir):
                atfp_path.write_bytes(b"fake-atfp")
                return atfp_path

            with mock.patch.object(
                features, "run_chemsailor"
            ) as run_chemsailor, mock.patch.object(
                features.arthor, "build_database", side_effect=fake_arthor
            ), mock.patch.object(
                features.arthor, "version", return_value="smi2atfp v3.4.7"
            ), mock.patch.object(
                features, "generate_sybyl_features",
                return_value=np.zeros((1, 25), dtype=np.int8),
            ):
                result = features.build_features(
                    reactants,
                    root / "features",
                    skip_remote=True,
                )

            self.assertIsNone(result)
            self.assertTrue(
                (root / "features" / "reactants.atm_map.smi").is_file()
            )
            self.assertTrue(
                (root / "features" / "reactants.atm_map.sybyl.npy").is_file()
            )
            self.assertTrue((root / "features" / "reactants.atfp").is_file())
            self.assertTrue(
                (root / "features" / "reactants.features.json").is_file()
            )
            run_chemsailor.assert_not_called()

    def test_chemsailor_can_run_through_a_specific_python(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "test.smi"
            input_path.write_text("C\tC\t0\n", encoding="utf-8")
            input_path.with_suffix(".cfs").write_bytes(b"features")

            with mock.patch.object(features.subprocess, "run") as run:
                features.run_chemsailor(
                    input_path,
                    ("/env/p37/bin/python", "/production/genCSfeats.py"),
                )

            run.assert_called_once_with(
                [
                    "/env/p37/bin/python",
                    "/production/genCSfeats.py",
                    "-m",
                    str(input_path.resolve()),
                    "-r",
                ],
                cwd=str(input_path.parent),
                check=True,
            )

    def test_reads_directory_form_cfs_in_filename_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            cfs_path = Path(temporary_directory) / "reactants.atm_map.cfs"
            cfs_path.mkdir()
            for filename, synthon in (("part-02.cfs", "N[*:1]"),
                                      ("part-01.cfs", "C[*:1]")):
                with (cfs_path / filename).open("wb") as handle:
                    pickle.dump((synthon, synthon, np.ones(128)), handle)

            self.assertTrue(features.cfs_exists(cfs_path))
            self.assertEqual(
                [record[1] for record in features.read_cfs(cfs_path)],
                ["C[*:1]", "N[*:1]"],
            )

    def test_empty_directory_is_not_a_complete_cfs_database(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            cfs_path = Path(temporary_directory) / "reactants.atm_map.cfs"
            cfs_path.mkdir()

            self.assertFalse(features.cfs_exists(cfs_path))

    def test_directory_form_cfs_allows_local_features_to_resume(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reactants = root / "reactants.tsv"
            reactants.write_text(
                "synthon\tfeature_index\nC[*:1]\t0\n", encoding="utf-8"
            )
            cfs_path = root / "features" / "reactants.atm_map.cfs"
            cfs_path.mkdir(parents=True)
            with (cfs_path / "part-01.cfs").open("wb") as handle:
                pickle.dump(("C[*:1]", "C[*:1]", np.ones(128)), handle)

            def fake_arthor(smiles_path, atfp_path, jobs, arthor_dir):
                atfp_path.write_bytes(b"fake-atfp")
                return atfp_path

            with mock.patch.object(
                features.arthor, "build_database", side_effect=fake_arthor
            ), mock.patch.object(
                features.arthor, "version", return_value="smi2atfp v3.4.7"
            ), mock.patch.object(
                features, "generate_sybyl_features",
                return_value=np.zeros((1, 25), dtype=np.int8),
            ), mock.patch.object(features, "run_chemsailor") as run_chemsailor:
                result = features.build_features(
                    reactants, root / "features", workers=1, skip_remote=True
                )

            self.assertEqual(result, cfs_path.resolve())
            run_chemsailor.assert_not_called()
            self.assertTrue(
                (root / "features" / "reactants.atm_map.sybyl.npy").is_file()
            )
            self.assertTrue((root / "features" / "reactants.atfp").is_file())

    def test_attachment_labels_are_normalised_in_left_to_right_order(self):
        self.assertEqual(
            features.attachment_map_smiles("C[2*].N[1*]"),
            "C[*:1].N[*:2]",
        )

    def test_otava_attachment_atoms_are_normalised(self):
        examples = {
            "CC[U]": "CC[*:1]",
            "[Np]N": "[*:1]N",
            "C=[Pu]": "C=[*:1]",
            "[Am]S": "[*:1]S",
        }
        for smiles, expected in examples.items():
            with self.subTest(smiles=smiles):
                self.assertEqual(features.attachment_map_smiles(smiles), expected)

    def test_ordinary_building_block_is_retained_for_features(self):
        self.assertEqual(features.feature_smiles("CC(=O)O"), "CC(=O)O")

    def test_cfs_alignment_uses_normalised_mapped_smiles(self):
        synthon = "C([*:2])N[*:1]"
        mapped_smiles = "C([*:1])N[*:2]"
        records = (
            (mapped_smiles, mapped_smiles, np.ones(128)),
            (synthon, mapped_smiles, np.ones(128)),
        )

        for record in records:
            with self.subTest(record=record[:2]):
                self.assertEqual(
                    features.order_cfs_records([record], [synthon]),
                    [record],
                )

    def test_builds_aligned_feature_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reactants = root / "reactants.tsv"
            columns = ("synthon", "feature_index")
            with reactants.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
                writer.writeheader()
                writer.writerows(
                    [
                        {"synthon": "C[*:1]", "feature_index": "0"},
                        {"synthon": "N[*:1]", "feature_index": "1"},
                        {"synthon": "C[*:1]", "feature_index": "0"},
                    ]
                )

            def fake_chemsailor(input_path, command):
                output = input_path.with_suffix(".cfs")
                with output.open("wb") as handle:
                    for synthon in ("N[*:1]", "C[*:1]"):
                        pickle.dump((synthon, synthon, np.ones(128)), handle)
                return output

            def fake_arthor(smiles_path, atfp_path, jobs, arthor_dir):
                atfp_path.write_bytes(b"fake-atfp")
                return atfp_path

            fake_sybyl = np.zeros((2, 25), dtype=np.int8)
            chemsailor_patch = mock.patch.object(
                features, "run_chemsailor", side_effect=fake_chemsailor
            )
            with chemsailor_patch as run_chemsailor, \
                    mock.patch.object(features.arthor, "build_database", side_effect=fake_arthor), \
                    mock.patch.object(features.arthor, "version", return_value="smi2atfp v3.4.7"), \
                    mock.patch.object(features, "generate_sybyl_features", return_value=fake_sybyl):
                cfs = features.build_features(reactants, root / "features", workers=1)
                features.build_features(reactants, root / "features", workers=1)

            self.assertTrue(cfs.is_file())
            self.assertEqual(run_chemsailor.call_count, 1)
            self.assertEqual(
                [record[1] for record in features.read_cfs(cfs)],
                ["N[*:1]", "C[*:1]"],
            )
            self.assertEqual(
                [
                    record[1] for record in features.order_cfs_records(
                        features.read_cfs(cfs), ["C[*:1]", "N[*:1]"]
                    )
                ],
                ["C[*:1]", "N[*:1]"],
            )
            self.assertTrue((root / "features" / "reactants.atfp").is_file())
            self.assertTrue((root / "features" / "reactants.arthor.smi").is_file())
            self.assertEqual(np.load(cfs.with_suffix(".sybyl.npy")).shape, (2, 25))
            metadata = json.loads(
                (root / "features" / "reactants.features.json").read_text()
            )
            self.assertEqual(metadata["rows"], 2)
            self.assertEqual(metadata["arthor_bits"], 1024)


if __name__ == "__main__":
    unittest.main()
