# Development experiments

Each experiment keeps its scripts in one directory and writes generated files
under an `outputs/`, `results/`, or `work/` subdirectory. Those generated
directories are ignored by Git.

| Directory | Purpose |
| --- | --- |
| `enumeration_selection/` | Inspect enumeration and building-block selection output. |
| `enumeration_size/` | Calculate GApars search-space sizes by reaction sequence. |
| `fragment_selection/` | Compare fragment scores with full-product similarity. |
| `reactant_search/` | Run ad hoc substructure searches over reactant indexes. |
| `redocking/` | Assemble old docking systems and redock their references. |
| `reference_fragmentation/` | Inspect reference fragmentation hypotheses. |
| `rediscovery/` | Prepare and run the fragment-first rediscovery benchmark. |

Do not place reusable application code here. Shared implementations belong in
`scripts/`; this directory is for small experiments and validation drivers.
