import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from dev.rediscovery import prepare_rediscovery, test_rediscovery
from scripts import select_enumerations


def write_reactants(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("SMILES", "iky", "code", "SMILES_synthon"))
        writer.writerows(rows)


def test_prepare_writes_role_and_unique_feature_mappings(tmp_path):
    first = tmp_path / "first.smi"
    second = tmp_path / "second.smi"
    write_reactants(first, [
        ("CC", "key1", "A1", "C[U]"),
        ("CCC", "key2", "A2", "CC[U]"),
    ])
    write_reactants(second, [
        ("CN", "key3", "B1", "N[U]"),
        ("CC", "key1", "B2", "C[U]"),
    ])
    config = tmp_path / "test_pars.new"
    config.write_text(
        "# Reactant\n"
        "r1:\tfirst.smi\n"
        "r2:\tsecond.smi\n\n"
        "# Fixed\n\n"
        "# Reaction Sequence 1\n"
        "R1:\ttest\t[C:1]-[U].[U]-[N:2]>>[C:1]-[N:2]\tr1+r2:p1\n",
        encoding="utf-8",
    )

    outdir = tmp_path / "prepared"
    metadata_path = prepare_rediscovery.prepare(
        config, outdir, skip_features=True
    )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["role_rows"] == 4
    assert metadata["unique_synthons"] == 3
    assert metadata["sequences"][0]["combination_count"] == 4
    roles = list(csv.DictReader(
        (outdir / "roles.tsv").open(encoding="utf-8"), delimiter="\t"
    ))
    assert [row["code"] for row in roles] == ["A1", "A2", "B1", "B2"]
    assert roles[0]["feature_index"] == roles[3]["feature_index"]


def test_prepare_infers_reaction_specific_synthons_from_legacy_files(tmp_path):
    amines = tmp_path / "amines.smi"
    acid_chlorides = tmp_path / "acid_chlorides.smi"
    legacy_header = "SMILES\tinchi\tcatalog_id\tsource\tprice_1g\tID\n"
    amines.write_text(
        legacy_header + "CN\tkey-a\t\t\t\t10\n",
        encoding="utf-8",
    )
    acid_chlorides.write_text(
        legacy_header + "CC(=O)Cl\tkey-b\t\t\t\t20\n",
        encoding="utf-8",
    )
    config = tmp_path / "legacy_pars.new"
    config.write_text(
        "# Reactant\n"
        "r1:\tamines.smi\n"
        "r2:\tacid_chlorides.smi\n\n"
        "# Fixed\n\n"
        "# Reaction Sequence 1\n"
        "R1:\tAmide coupling\t[NH2:1].[C:2](=O)Cl>>[NH:1][C:2](=O)\tr1+r2:p1\n",
        encoding="utf-8",
    )

    outdir = tmp_path / "prepared"
    prepare_rediscovery.prepare(config, outdir, skip_features=True)
    roles = list(csv.DictReader(
        (outdir / "roles.tsv").open(encoding="utf-8"), delimiter="\t"
    ))

    assert [row["code"] for row in roles] == ["10", "20"]
    assert all("[*:1]" in row["synthon"] for row in roles)
    assert "Cl" not in roles[1]["synthon"]


def test_read_reactants_accepts_wuxi_wxid_column(tmp_path):
    reactants = tmp_path / "WXDL_SA_1.smi"
    reactants.write_text(
        "smiles\tinchikey\twxid\n"
        "CC(=O)O\tQTBSBXVTEAMEQO-UHFFFAOYSA-N\tSA00001\n",
        encoding="utf-8",
    )

    rows = prepare_rediscovery.read_reactants(reactants)

    assert rows == [{
        "SMILES": "CC(=O)O",
        "SMILES_synthon": "",
        "code": "SA00001",
        "source_line": 2,
    }]


def test_prepare_wuxi_reuses_selection_index_and_global_features(tmp_path):
    wuxi_root = tmp_path / "wuxi"
    reactants_dir = wuxi_root / "reactants"
    features_dir = wuxi_root / "features"
    reactants_dir.mkdir(parents=True)
    features_dir.mkdir()
    source = reactants_dir / "WXDL_SB_2.smi"
    source.write_text(
        "smiles\tinchikey\twxid\n"
        "O.O.O=C(O[Ca]OC(=O)CO)CO\tkey\tSB00578\n",
        encoding="utf-8",
    )
    config = wuxi_root / "WXE0038_gapars.new"
    config.write_text(
        "# Reactant\n"
        "r1:\treactants/WXDL_SB_2.smi\n\n"
        "# Fixed\n\n"
        "# Reaction Sequence 1\n"
        "R1:\tWXRXN012\t[C:1](=O)[OH]>>[C:1](=O)N\tr1:p1\n",
        encoding="utf-8",
    )
    with (wuxi_root / "reactants.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow((
            "smiles", "synthon", "feature_index", "reactant_id",
            "reactant_file", "enumeration", "reaction_id",
            "reactant_position", "core",
        ))
        writer.writerow((
            "O=C([O-])CO", "O=C(CO)[*:1]", "16585", "SB00578",
            "reactants/WXDL_SB_2.smi", '["WXE0038"]', "WXRXN012", "0",
            "True",
        ))
    for name in (
        "reactants.atm_map.cfs", "reactants.atm_map.sybyl.npy",
        "reactants.atfp", "reactants.arthor.smi", "reactants.features.json",
    ):
        (features_dir / name).write_bytes(b"fixture")

    outdir = tmp_path / "prepared"
    metadata_path = prepare_rediscovery.prepare(
        config, outdir, wuxi_root=wuxi_root
    )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    roles = list(csv.DictReader(
        (outdir / "roles.tsv").open(encoding="utf-8"), delimiter="\t"
    ))
    assert metadata["mode"] == "wuxi_indexed"
    assert metadata["enumeration"] == "WXE0038"
    assert roles[0]["code"] == "SB00578"
    assert roles[0]["smiles"] == "O=C([O-])CO"
    assert roles[0]["synthon"] == "O=C(CO)[*:1]"
    assert roles[0]["feature_index"] == "16585"
    assert roles[0]["source_index"] == "0"
    assert not (outdir / "reactants.tsv").exists()
    assert not (outdir / "features").exists()


def test_shared_fragment_role_assignments_enforce_selection_structure():
    sequence = {
        "roles": ["r1", "r2", "r3"],
        "core_roles": ["r1"],
        "steps": [("RXN1", "smarts", ["r2", "r1"], "p1")],
    }
    hypothesis = {
        "mode": "core",
        "fragments": {"core": "C", "a": "N", "b": "O"},
    }

    assignments = list(select_enumerations.fragment_role_assignments(
        sequence, hypothesis
    ))

    assert len(assignments) == 2
    assert all(assignment["r1"] == ("core",) for assignment in assignments)
    assert {
        (assignment["r2"], assignment["r3"])
        for assignment in assignments
    } == {(("a",), ("b",)), (("b",), ("a",))}


def test_indexed_target_uses_known_role_synthons():
    sequence = {
        "name": "RS#58",
        "roles": ["r6", "r1", "r23"],
        "core_roles": ["r1"],
        "steps": [("RXN", "smarts", ["r6", "r1"], "p1")],
    }
    roles = {
        "RS#58": {
            "r6": [{"code": "SE0994", "synthon": "CC[*:1]"}],
            "r1": [{"code": "LN00008312", "synthon": "C([*:1])[*:2]"}],
            "r23": [{"code": "QR00118", "synthon": "N[*:1]"}],
        }
    }

    _, hypotheses = test_rediscovery.indexed_target_hypothesis(
        "CCN",
        "RS#58",
        {"r1": "LN00008312", "r6": "SE0994", "r23": "QR00118"},
        [sequence],
        roles,
    )

    assert hypotheses == [{
        "id": "indexed_RS58",
        "mode": "core",
        "fragments": {
            "a": "CC[*:1]",
            "core": "C([*:1])[*:2]",
            "b": "N[*:1]",
        },
    }]
    assert len(list(test_rediscovery.sequence_fragment_assignments(
        sequence, hypotheses[0]
    ))) == 2


def test_inferred_synthon_keeps_product_aromaticity_off_open_bonds():
    reaction_smarts = (
        "[N&H2:1][c:2][c:3][C:4]=O."
        "[C:5](=O)[C&H2:6][C:7](=[O:9])[N:8]>>"
        "[n&H0:1]1[c:2][c:3][c:4][c:6]"
        "(-,:[C:7](=[O:9])[N:8])[c:5]1"
    )
    reactants = (
        (0, "COc1ccc(N)c(C(C)=O)c1OC"),
        (0, "Nc1ncccc1C(=O)c1ccc(F)cc1"),
        (0, "Nc1ncccc1C(=O)c1cc(F)cc(F)c1"),
        (0, "COc1ccc(N)c(C(=O)c2ccccc2)c1"),
        (0, "Nc1cc(Cl)ccc1C(=O)c1ccc(F)cc1"),
        (0, "Cc1cccc(N)c1C(=O)c1ccccc1"),
        (0, "Nc1ncc(Cl)cc1C(=O)Cc1cccc(F)c1"),
        (0, "Nc1ncccc1C(=O)c1cccc(Cl)c1"),
        (0, "Nc1ccccc1C(=O)C1CC1"),
        (0, "Nc1cccc2c1C(=O)CC2"),
        (1, "CC(=O)CC(=O)N"),
    )
    for position, reactant_smiles in reactants:
        prepared = prepare_rediscovery.wuxi_converter.prepare_synthon_reaction(
            reaction_smarts, position, "Friedlander regression test"
        )
        reactant = Chem.MolFromSmiles(reactant_smiles)
        synthons = prepare_rediscovery.wuxi_converter.reactant_synthons(
            reactant, prepared, "Friedlander regression test"
        )

        assert synthons
        for smiles in synthons:
            synthon = Chem.MolFromSmiles(smiles)
            assert synthon is not None
            dummy_atoms = [
                atom for atom in synthon.GetAtoms()
                if atom.GetAtomicNum() == 0
            ]
            assert len(dummy_atoms) == 2
            assert all(
                bond.GetBondType() == Chem.BondType.SINGLE
                for atom in dummy_atoms
                for bond in atom.GetBonds()
            )


def test_assignments_cover_every_fragment_with_more_roles_than_fragments():
    assignments = list(test_rediscovery.role_fragment_assignments(
        ("r1", "r2", "r3"), ("a", "b")
    ))
    assert len(assignments) == 6
    assert all(set(assignment) == {"a", "b"} for assignment in assignments)


def test_best_first_candidates_use_best_sum_across_assignments():
    sequence = {
        "name": "RS#1",
        "steps": [("test", None, ["r1", "r2", "r3"], "p1")],
    }
    hypothesis = {"id": "coupling1", "fragments": {"a": "A", "b": "B"}}
    scores = {}
    values = {
        ("r1", "a"): [0.9, 0.1], ("r1", "b"): [0.1, 0.2],
        ("r2", "a"): [0.8, 0.1], ("r2", "b"): [0.2, 0.1],
        ("r3", "a"): [0.1, 0.2], ("r3", "b"): [0.7, 0.1],
    }
    for (role, fragment), role_values in values.items():
        scores[test_rediscovery.score_key(
            "RS#1", "coupling1", role, fragment, "ecfp4"
        )] = np.asarray(role_values, dtype=np.float32)

    streams = test_rediscovery.candidate_streams(
        "ecfp4", [hypothesis], [sequence], scores, {}, top_k=2
    )
    candidates = list(test_rediscovery.merge_streams(streams, limit=3))

    assert candidates[0]["row_indices"] == (0, 0, 0)
    assert candidates[0]["assignment"] == ("a", "a", "b")
    assert candidates[0]["score"] == np.float32(2.4)
    assert [item["score"] for item in candidates] == sorted(
        (item["score"] for item in candidates), reverse=True
    )


def test_product_cache_falls_back_to_original_reactant_smiles(tmp_path):
    sequence = {
        "name": "RS#1",
        "steps": [(
            "coupling",
            AllChem.ReactionFromSmarts("[C:1].[N:2]>>[C:1][N:2]"),
            ["r1", "r2"],
            "p1",
        )],
    }
    roles = {
        "RS#1": {
            "r1": [{"code": "C", "synthon": "[U]", "smiles": "C"}],
            "r2": [{"code": "N", "synthon": "[U]", "smiles": "N"}],
        }
    }
    item = {
        "sequence": "RS#1",
        "roles": ("r1", "r2"),
        "row_indices": (0, 0),
    }
    cache = test_rediscovery.ProductCache(
        tmp_path / "products.sqlite", [sequence], roles, {}, "fixture"
    )
    try:
        smiles, product_key = cache.product(item)
    finally:
        cache.close()

    assert smiles == "CN"
    assert product_key


def test_evaluate_method_reports_best_product_ecfp4_when_target_missing(tmp_path):
    target = Chem.MolFromSmiles("CCO")
    products = ("CCCC", "CCN")

    class FakeProductCache(object):
        def product(self, item):
            molecule = Chem.MolFromSmiles(item["product_smiles"])
            return item["product_smiles"], Chem.MolToInchiKey(molecule)

        def commit(self):
            pass

    candidates = [
        {
            "sequence": "RS#1",
            "roles": ("r1",),
            "row_indices": (0,),
            "score": 2.0 - index,
            "hypothesis": "coupling1",
            "assignment": ("a",),
            "product_smiles": smiles,
        }
        for index, smiles in enumerate(products)
    ]
    roles = {"RS#1": {"r1": [{"code": "A1"}]}}
    target_fingerprint = test_rediscovery.ecfp4_fingerprint(target)
    expected = [
        DataStructs.TanimotoSimilarity(
            target_fingerprint,
            test_rediscovery.ecfp4_fingerprint(Chem.MolFromSmiles(smiles)),
        )
        for smiles in products
    ]

    result = test_rediscovery.evaluate_method(
        "ecfp4",
        iter(candidates),
        FakeProductCache(),
        roles,
        Chem.MolToInchiKey(target),
        target_fingerprint,
        10,
        10,
        tmp_path / "top.tsv",
    )

    best_index = int(np.argmax(expected))
    assert result["target_found"] == "False"
    assert float(result["best_product_ecfp4_similarity"]) == round(
        expected[best_index], 6
    )
    assert result["best_product_rank"] == best_index + 1
    assert result["best_product_smiles"] == products[best_index]
    top_rows = list(csv.DictReader(
        (tmp_path / "top.tsv").open(encoding="utf-8"), delimiter="\t"
    ))
    assert "target_ecfp4_similarity" in top_rows[0]
