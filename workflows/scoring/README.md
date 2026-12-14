# Selection scoring profiles

Pass a profile to `select_enumerations.py` with `--scoring-config`, or set
`SCORING_CONFIG` when running `workflows/select_wuxi.sh`.

Fragment components are `ecfp4`, `sybyl`, `wecfp4` and `chemsailor`.
`ecfp4` is the exhaustive 1024-bit binary ECFP4 Tanimoto score returned by
NextMove Arthor. `wecfp4 = sqrt(ecfp4 * sybyl)`. ChemSailor is squared cosine
similarity.

Supported methods:

- `threshold_any`: keep if any named component reaches its threshold.
- `threshold_all`: keep if every named component reaches its threshold.
- `weighted_sum`: weighted arithmetic sum followed by one threshold.
- `geometric_mean`: weighted geometric mean followed by one threshold.

Weights must sum to 1. Optional `minimums` provide component-level gates for
weighted methods.

New profiles may contain separate `fragment_filter` and `enumeration_filter`
blocks. The fragment filter selects building-block subsets and creates the
optional factorised mask. The enumeration filter scores combinations from
those subsets and accepts or rejects the entire enumeration/reaction sequence.

Enumeration components are:

- `proxy_sim`: squared cosine similarity between the summed fragment
  ChemSailor embedding and the full reference embedding.
- `proxy_bioml_probability`: predicted active-class probability.
- `proxy_bioml_activity`: predicted activity from the bioML regression model.
- `proxy_bioml_similarity`: nearest-active Arthor similarity using a
  disconnected, attachment-stripped fragment proxy.

The example `proxy_union.json` preserves the base `vsBIOml.py` applicability
gates through `minimums`: active probability >= 0.10, predicted activity >=
4.0 and nearest-active similarity >= 0.20. These gates are mandatory even
when the main enumeration method is `threshold_any`.

The three bioML components require `--uniprot`, or the `UNIPROT` environment
variable when using `workflows/select_wuxi.sh`. Model folders default to
`/opt/pharmenable/Models/BIOmodels/MLmodels/<UNIPROT>`.

Use `--no-masks` or `WRITE_MASKS=0` to omit masks. Proxy combinations are
evaluated exhaustively up to `--max-proxy-combinations`; larger spaces use a
deterministic sample of that size.

To add a component, add its calculation function and registry entry to
`scripts/fragment/similarity.py`. The selection and reporting code discovers
component names from the active profile. Only requested components and their
declared dependencies are calculated.

To add a combination method, implement one function in
`scripts/fragment/scoring.py` and register it in `COMBINERS`.
