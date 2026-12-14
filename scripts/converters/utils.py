"""Small utilities shared by vendor data converters."""

import csv
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROPERTY_HEADER = re.compile(r"^>\s*<([^>]+)>")
REACTION_ID_PREFIXES = {
    "wuxi": "WXRXN",
    "enamine": "ENRXN",
    "chemspace": "CSRXN",
}
MANIFEST_COLUMNS = (
    "enumeration_id",
    "provider",
    "library",
    "reaction_ids",
    "reaction_smarts",
    "sequence_count",
    "enumeration_size",
    "config_path",
)
REACTION_COLUMNS = ("reaction_id", "reaction_smarts")
REACTANT_INDEX_COLUMNS = (
    "smiles",
    "synthon",
    "feature_index",
    "reactant_id",
    "reactant_file",
    "enumeration",
    "reaction_id",
    "reactant_position",
    "core",
)


class ConversionError(ValueError):
    pass


def repository_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def read_tsv(path, columns):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != tuple(columns):
            raise ConversionError(f"Unexpected header in {path}")
        return list(reader)


def write_tsv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            delimiter="\t",
            lineterminator="\n",
            quoting=csv.QUOTE_NONE,
            quotechar=None,
        )
        writer.writeheader()
        writer.writerows(rows)


def standard_form(value):
    """Format a chemical-space size in scientific notation to one decimal place."""
    return f"{int(value):.1e}"


def read_sdf_properties(path, required_properties):
    """Read selected SDF properties without constructing molecule objects."""
    path = Path(path)
    required = {name.lower() for name in required_properties}
    records = []
    properties = {}
    property_name = None
    property_value = []
    record_has_content = False

    def finish_property():
        nonlocal property_name, property_value
        if property_name in required:
            properties[property_name] = "\n".join(property_value).strip()
        property_name = None
        property_value = []

    def finish_record():
        finish_property()
        missing = [name for name in required_properties if not properties.get(name.lower())]
        if missing:
            raise ConversionError(
                f"{path}: record {len(records) + 1} is missing {', '.join(missing)}"
            )
        records.append(dict(properties))
        properties.clear()

    try:
        handle = path.open("r", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ConversionError(f"Could not read {path}: {exc}") from exc

    with handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if line == "$$$$":
                if record_has_content:
                    finish_record()
                record_has_content = False
                continue

            record_has_content = True
            match = PROPERTY_HEADER.match(line)
            if match:
                finish_property()
                property_name = match.group(1).strip().lower()
            elif property_name is not None:
                if line == "":
                    finish_property()
                else:
                    property_value.append(line)

    if record_has_content:
        finish_record()
    if not records:
        raise ConversionError(f"No records found in {path}")
    return records


def checked_tsv_value(value, source):
    value = str(value)
    if "\t" in value or "\n" in value or "\r" in value:
        raise ConversionError(f"Tabs or newlines are not supported in {source}")
    return value
