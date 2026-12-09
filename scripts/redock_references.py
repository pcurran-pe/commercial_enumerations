#!/usr/bin/env python3
"""Redock each validation system's reference ligand with vsGOLD.py."""

import argparse
import ast
import re
import shlex
import shutil
import subprocess
from pathlib import Path


PARAMETER_LINE = re.compile(r"^\s*>?\s*([^#:\n]+?)\s*:\s*(.*?)\s*$")
VALUE_OPTIONS = (
    ("protein", "-P"),
    ("ensemble", "-E"),
    ("water", "-w"),
    ("lig", "-l"),
    ("center", "-c"),
    ("res", "-r"),
    ("ph4", "-p"),
    ("scf", "-f"),
    ("runs", "-s"),
    ("tophits", "-H"),
    ("cores", "-n"),
)
PATH_OPTIONS = {"protein", "ensemble", "water", "lig", "res", "ph4", "scf"}
LIST_PATH_OPTIONS = {"ensemble", "water"}
FLAG_OPTIONS = (("minimize", "-m"), ("flipamide", "-a"))
EMPTY_VALUES = {"", "none", "null", "false", "[]", "-"}


def clean_value(value):
    return value.split("#", 1)[0].strip().strip("'\"")


def read_parameters(pars_path):
    parameters = {}
    for line in pars_path.read_text(encoding="utf-8").splitlines():
        match = PARAMETER_LINE.match(line)
        if not match:
            continue
        parameters[match.group(1).strip().lower()] = clean_value(match.group(2))
    return parameters


def path_items(value):
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        parsed = None
    if isinstance(parsed, (list, tuple)):
        return [str(item) for item in parsed]
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_path_value(value, pars_dir, is_list=False):
    items = path_items(value) if is_list else [value]
    resolved = []
    for item in items:
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = pars_dir / path
        resolved.append(str(path.resolve()))
    return ",".join(resolved)


def enabled(value):
    return value.strip().lower() in {"1", "true", "yes", "on"}


def build_command(pars_path, executable="vsGOLD.py", cores=None):
    parameters = read_parameters(pars_path)
    missing = [key for key in ("protein", "lig") if not parameters.get(key)]
    if missing:
        raise ValueError(f"missing required parameter(s): {', '.join(missing)}")

    command = [executable]
    for key, option in VALUE_OPTIONS:
        value = parameters.get(key, "")
        if key == "cores" and cores is not None:
            value = str(cores)
        if value.lower() in EMPTY_VALUES:
            continue
        if key in PATH_OPTIONS:
            value = resolve_path_value(
                value, pars_path.parent, is_list=key in LIST_PATH_OPTIONS
            )
        command.extend((option, value))

    ligand = resolve_path_value(parameters["lig"], pars_path.parent)
    command.extend(("-M", ligand))
    for key, option in FLAG_OPTIONS:
        if enabled(parameters.get(key, "")):
            command.append(option)
    return command


def input_paths(command):
    path_options = {"-P", "-E", "-w", "-l", "-r", "-p", "-f", "-M"}
    paths = []
    for index, argument in enumerate(command[:-1]):
        if argument not in path_options:
            continue
        paths.extend(Path(item) for item in command[index + 1].split(","))
    return paths


def run_name(pars_path):
    suffix = ".gold_docking.pars"
    return pars_path.name[: -len(suffix)] if pars_path.name.endswith(suffix) else pars_path.stem


def option_value(command, option):
    return command[command.index(option) + 1]


def set_option(command, option, value):
    command[command.index(option) + 1] = str(value)


def redock(validation_dir, executable="vsGOLD.py", cores=None, dry_run=False):
    pars_files = sorted(validation_dir.glob("*/dockruns/*.gold_docking.pars"))
    if not pars_files:
        print(f"No docking parameter files found under {validation_dir}")
        return {"found": 0, "run": 0, "failed": 0}

    completed = 0
    failed = 0
    for pars_path in pars_files:
        project_dir = pars_path.parent.parent
        output_dir = project_dir / "redocking" / run_name(pars_path)
        try:
            command = build_command(pars_path, executable=executable, cores=cores)
        except (OSError, ValueError) as exc:
            failed += 1
            print(f"SKIP\t{pars_path}\t{exc}")
            continue

        missing = sorted({path for path in input_paths(command) if not path.is_file()})
        if missing:
            failed += 1
            print(f"SKIP\t{pars_path}\tmissing input(s): {', '.join(map(str, missing))}")
            continue

        ligand = Path(option_value(command, "-l"))
        staged_ligand = output_dir / f"{run_name(pars_path)}.3D.sdf"
        set_option(command, "-M", staged_ligand)

        print(f"RUN\t{pars_path}")
        print(f"  CWD\t{output_dir}")
        print(f"  MOLFILE\t{ligand} -> {staged_ligand}")
        print(f"  CMD\t{shlex.join(command)}")
        if dry_run:
            continue

        if output_dir.exists() and any(output_dir.iterdir()):
            failed += 1
            print(f"FAIL\t{pars_path}\toutput directory is not empty")
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ligand, staged_ligand)
        result = subprocess.run(command, cwd=output_dir, check=False)
        if result.returncode:
            failed += 1
            print(f"FAIL\t{pars_path}\texit code {result.returncode}")
            continue
        completed += 1
        print(f"DONE\t{pars_path}")

    print(
        f"Summary: found={len(pars_files)} run={completed} "
        f"failed={failed} dry_run={dry_run}"
    )
    return {"found": len(pars_files), "run": completed, "failed": failed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "validation_dir",
        nargs="?",
        type=Path,
        default=Path.cwd() / "validation_set",
        help="Validation-set directory (default: ./validation_set)",
    )
    parser.add_argument(
        "--vsgold",
        default="vsGOLD.py",
        help="vsGOLD executable or path (default: vsGOLD.py)",
    )
    parser.add_argument("--cores", type=int, help="Override cores from every pars file")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without running them"
    )
    args = parser.parse_args()
    if args.cores is not None and args.cores < 1:
        parser.error("--cores must be positive")

    stats = redock(
        args.validation_dir.resolve(),
        executable=args.vsgold,
        cores=args.cores,
        dry_run=args.dry_run,
    )
    if stats["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
