#!/usr/bin/env python3
"""Collect portable GOLD docking configurations from old projects."""

import argparse
import ast
import re
import shutil
from dataclasses import dataclass
from pathlib import Path


DEFAULT_SOURCE_DIR = Path("/work/Projects/MPro/4_LigDesign/ScaffoldReplacement")
MOLFILE_PLACEHOLDER = "__INPUT_MOLFILE__"
PATH_SUFFIXES = {".mol2", ".sdf", ".ph4", ".ph4s"}
PARAMETER_LINE = re.compile(r"^(?P<prefix>\s*[^#:\n]+?\s*:\s*)(?P<value>.*?)(?P<newline>\r?\n?)$")


@dataclass(frozen=True)
class InputReference:
    text: str
    source: Path


@dataclass(frozen=True)
class DockingSystem:
    project_id: str
    pars_path: Path
    ligdesign_dir: Path
    inputs: tuple[InputReference, ...]
    missing: tuple[Path, ...]


def split_path_values(value):
    """Return path-like scalar values while retaining their original text."""
    stripped = value.strip()
    if not stripped or stripped.startswith("#"):
        return []

    comment = stripped.split("#", 1)[0].strip()
    try:
        parsed = ast.literal_eval(comment)
    except (SyntaxError, ValueError):
        parsed = None

    if isinstance(parsed, str):
        candidates = [parsed]
    elif isinstance(parsed, (list, tuple)) and all(
        isinstance(item, str) for item in parsed
    ):
        candidates = list(parsed)
    else:
        candidates = [part.strip().strip("'\"") for part in comment.split(",")]

    return [candidate for candidate in candidates if candidate]


def looks_like_path(path_text, resolved_path):
    path = Path(path_text)
    return (
        resolved_path.is_file()
        or path.is_absolute()
        or path_text.startswith(("./", "../"))
        or path.suffix.lower() in PATH_SUFFIXES
    )


def parameter_key(prefix):
    key = prefix.split(":", 1)[0].strip()
    return key.lstrip(">- ").strip().lower()


def inspect_pars(pars_path, project_id, ligdesign_dir):
    inputs = []
    missing = []
    lines = pars_path.read_text(encoding="utf-8").splitlines(keepends=True)
    molfiles = set()
    for line in lines:
        match = PARAMETER_LINE.match(line)
        if not match or parameter_key(match.group("prefix")) != "molfile":
            continue
        for path_text in split_path_values(match.group("value")):
            source = Path(path_text).expanduser()
            if not source.is_absolute():
                source = pars_path.parent / source
            molfiles.add(source.resolve())

    for line in lines:
        match = PARAMETER_LINE.match(line)
        if not match or parameter_key(match.group("prefix")) == "molfile":
            continue
        for path_text in split_path_values(match.group("value")):
            source = Path(path_text).expanduser()
            if not source.is_absolute():
                source = pars_path.parent / source
            source = source.resolve()
            if not looks_like_path(path_text, source):
                continue
            if source in molfiles:
                continue
            inputs.append(InputReference(path_text, source))
            if not source.is_file():
                missing.append(source)

    return DockingSystem(
        project_id=project_id,
        pars_path=pars_path.resolve(),
        ligdesign_dir=ligdesign_dir.resolve(),
        inputs=tuple(inputs),
        missing=tuple(dict.fromkeys(missing)),
    )


def discover_systems(source_dir):
    """Find docking parameter files below one ScaffoldReplacement directory."""
    if not source_dir.is_dir():
        raise ValueError(f"Source directory does not exist: {source_dir}")

    if source_dir.parent.name == "4_LigDesign":
        project_id = source_dir.parent.parent.name
    else:
        project_id = source_dir.name

    systems = []
    for pars_path in sorted(source_dir.rglob("*.gold_docking.pars")):
        systems.append(inspect_pars(pars_path, project_id, source_dir))
    return systems


def unique_destination(path, used_names):
    """Return a stable destination name, treating equal names as one input."""
    used_names.setdefault(path.name, path)
    return path.name


def rewritten_value(value, replacements):
    rewritten = value
    for old, new in sorted(replacements.items(), key=lambda item: -len(item[0])):
        rewritten = rewritten.replace(old, new)
    return rewritten


def write_system(system, output_root, project_names):
    project_dir = output_root / system.project_id
    inputs_dir = project_dir / "inputs"
    dockruns_dir = project_dir / "dockruns"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    dockruns_dir.mkdir(parents=True, exist_ok=True)

    used_names = project_names.setdefault(system.project_id, {})
    replacements = {}
    for reference in system.inputs:
        destination_name = unique_destination(reference.source, used_names)
        destination = inputs_dir / destination_name
        if not destination.exists():
            shutil.copy2(reference.source, destination)
        replacements[reference.text] = f"../inputs/{destination_name}"

    output_pars = dockruns_dir / system.pars_path.name
    if output_pars.exists():
        raise ValueError(f"Docking parameter destination already exists: {output_pars}")

    rewritten_lines = []
    for line in system.pars_path.read_text(encoding="utf-8").splitlines(keepends=True):
        match = PARAMETER_LINE.match(line)
        if not match:
            rewritten_lines.append(line)
            continue
        if parameter_key(match.group("prefix")) == "molfile":
            rewritten_lines.append(
                match.group("prefix")
                + MOLFILE_PLACEHOLDER
                + match.group("newline")
            )
            continue
        rewritten_lines.append(
            match.group("prefix")
            + rewritten_value(match.group("value"), replacements)
            + match.group("newline")
        )
    output_pars.write_text("".join(rewritten_lines), encoding="utf-8")
    return output_pars


def report_system(system, status):
    print(f"{status}\t{system.project_id}\t{system.pars_path}")
    for reference in system.inputs:
        print(f"  INPUT\t{reference.source}")
    for missing in system.missing:
        print(f"  MISSING\t{missing}")


def scrape(source_dir, output_root, dry_run=False):
    systems = discover_systems(source_dir)
    if not systems:
        print(f"No docking systems found under {source_dir}")
        return {"found": 0, "copied": 0, "skipped": 0}

    copied = 0
    skipped = 0
    project_names = {}
    for system in systems:
        if system.missing:
            skipped += 1
            report_system(system, "SKIP")
            continue
        if dry_run:
            report_system(system, "FOUND")
            continue
        try:
            output_pars = write_system(system, output_root, project_names)
        except (OSError, ValueError) as exc:
            skipped += 1
            print(f"SKIP\t{system.project_id}\t{system.pars_path}\t{exc}")
            continue
        copied += 1
        print(f"COPIED\t{system.project_id}\t{output_pars}")

    print(
        f"Summary: found={len(systems)} copied={copied} "
        f"skipped={skipped} dry_run={dry_run}"
    )
    return {"found": len(systems), "copied": copied, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help=f"Directory to search (default: {DEFAULT_SOURCE_DIR})",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path.cwd() / "validation_set",
        help="Output directory (default: ./validation_set)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report discovered systems and missing inputs without writing anything",
    )
    args = parser.parse_args()

    try:
        scrape(
            args.source_dir.resolve(),
            args.outdir.resolve(),
            dry_run=args.dry_run,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
