# Request: factorised Reactant Combination masks in GAmpo

## Summary

We are adding a cheap, fragment-based screening stage before GAmpo. This stage
selects promising building blocks without enumerating the full product space.
GAmpo then explores the selected space using the existing docking/MPO fitness
workflow.

The selected space cannot always be represented by independently reducing each
Reactant library. If a reference is split into fragments 1 and 2, a valid
combination must assign one Reactant to fragment 1 and the other to fragment 2.
Combining two Reactants that both match only fragment 1 must not be allowed.

The request is for GAmpo to accept an optional, factorised **Reactant
Combinations** sidecar for each Reaction Sequence. Reaction Sequences without a
sidecar must retain their current behaviour.

This repository contains a reference copy of GAmpo at:

`inspiration/GAmpo.py`

The upstream selection code will produce the sidecars. GAmpo only needs to load
and enforce them.

## Existing GAmpo representation

GAmpo currently:

1. Parses `r<n>` Reactants and `# Reaction Sequence <n>` sections from GApars.
2. Builds `rxnreacts[sid]`, the ordered Reactant labels used by a Reaction
   Sequence.
3. Encodes one Reactant row index per entry in `rxnreacts[sid]`, followed by the
   internal Reaction Sequence index, as a binary chromosome.
4. Creates random chromosomes for the initial population.
5. Performs bit-level crossover and mutation.
6. Decodes the chromosome with `bin2int()` and constructs the product in
   `react2prod()`.

The existing binary chromosome can be retained. A separate Combination Set gene
is not required: after decoding, the selected Reactant rows can be validated or
repaired against the sidecar.

## GApars extension

The selected GApars file will add one optional comment directive immediately
after a Reaction Sequence header:

```text
# Reaction Sequence 58
# Reactant Combinations<TAB>masks/WXE0038_RS058_reactant_combinations.npz
R1:<TAB>WXRXN018<TAB><SMARTS><TAB>r6+r1:p1
R2:<TAB>WXRXN017<TAB><SMARTS><TAB>r23+p1:p2
```

The sidecar path is relative to the GApars file. Existing parsers may continue
to treat the line as a comment.

## Why the mask is factorised

For two reference fragments, the allowed combinations are:

```text
Reactant Combination Set 1:
    r1 -> scaffold
    r6 -> fragment 1
    r23 -> fragment 2

Reactant Combination Set 2:
    r1 -> scaffold
    r6 -> fragment 2
    r23 -> fragment 1
```

The represented space is the union:

```text
(r1_scaffold x r6_fragment_1 x r23_fragment_2)
UNION
(r1_scaffold x r6_fragment_2 x r23_fragment_1)
```

It does not contain fragment-1/fragment-1 or fragment-2/fragment-2 pairings.
Storing the selected row arrays is much smaller than storing every allowed
combination explicitly.

## Sidecar format

The sidecar is a compressed NumPy `.npz` file. It contains:

- `metadata`: a scalar UTF-8 JSON string;
- sorted, unique `uint32` arrays containing zero-based Reactant row indices.

Example metadata:

```json
{
  "version": 1,
  "enumeration": "WXE0038",
  "reaction_sequence": 58,
  "reactants": ["r6", "r1", "r23"],
  "combination_count": 1234567,
  "reactant_files": {
    "r6": {
      "path": "reactants/WXDL_SE_1.smi",
      "rows": 1234,
      "sha256": "..."
    },
    "r1": {
      "path": "reactants/WXDL_CORE_018.smi",
      "rows": 8,
      "sha256": "..."
    },
    "r23": {
      "path": "reactants/WXDL_QR_2.smi",
      "rows": 4567,
      "sha256": "..."
    }
  },
  "combination_sets": [
    {
      "r6": "r6_fragment_1",
      "r1": "r1_scaffold",
      "r23": "r23_fragment_2"
    },
    {
      "r6": "r6_fragment_2",
      "r1": "r1_scaffold",
      "r23": "r23_fragment_1"
    }
  ]
}
```

Example arrays in the same `.npz` file:

```text
r1_scaffold       uint32 [0, 2, 5]
r6_fragment_1     uint32 [12, 44, 109, 238]
r6_fragment_2     uint32 [7, 51, 92]
r23_fragment_1    uint32 [3, 88, 121]
r23_fragment_2    uint32 [16, 35, 207, 411]
```

An array may be referenced by several Combination Sets but should be loaded only
once.

### Row-index contract

An index refers to the zero-based data-row position in the corresponding
Reactant file, excluding its header. It must address the same position used by
`reactants[rid][index]` inside GAmpo.

GAmpo should fail early if:

- the Reaction Sequence number does not match;
- the ordered Reactant labels do not match `rxnreacts[sid]`;
- a Combination Set does not provide exactly one pool for every Reactant;
- an array is empty, unsorted, duplicated or out of range;
- the Reactant row count or checksum does not match.

## Scaffold plus three fragments

The implementation must not assume two fragments or two Combination Sets. A
future reference may contain one scaffold and three fragments. With Reactants
`r1`, `r2`, `r3` and `r4`, the metadata may contain up to six valid fragment
assignments (`3!` permutations):

```json
"combination_sets": [
  {
    "r1": "r1_scaffold",
    "r2": "r2_fragment_1",
    "r3": "r3_fragment_2",
    "r4": "r4_fragment_3"
  },
  {
    "r1": "r1_scaffold",
    "r2": "r2_fragment_1",
    "r3": "r3_fragment_3",
    "r4": "r4_fragment_2"
  },
  {
    "r1": "r1_scaffold",
    "r2": "r2_fragment_2",
    "r3": "r3_fragment_1",
    "r4": "r4_fragment_3"
  },
  {
    "r1": "r1_scaffold",
    "r2": "r2_fragment_2",
    "r3": "r3_fragment_3",
    "r4": "r4_fragment_1"
  },
  {
    "r1": "r1_scaffold",
    "r2": "r2_fragment_3",
    "r3": "r3_fragment_1",
    "r4": "r4_fragment_2"
  },
  {
    "r1": "r1_scaffold",
    "r2": "r2_fragment_3",
    "r3": "r3_fragment_2",
    "r4": "r4_fragment_1"
  }
]
```

Chemically impossible assignments will simply be omitted. The loader and GA
operations should iterate over an arbitrary number of Reactants and Combination
Sets.

## Requested GAmpo behaviour

### 1. Parsing

- Recognise `# Reactant Combinations<TAB><path>` within the current Reaction
  Sequence.
- Resolve the path relative to the GApars file.
- Load and validate the sidecar after the GApars file has been parsed.

### 2. Repeated Reactants

`rxnreacts[sid]` should contain unique `r<n>` labels in first-appearance order.
For example:

```text
r1+r2+r1+r3:p1
```

has three chromosome entries: `r1`, `r2` and `r3`. The same selected `r1` row is
used in both reaction positions. This also fixes an existing inconsistency:
`react2prod()` already retrieves repeated labels using
`rxnreacts[sid].index(comp)`, so later duplicate genes are currently unused.

### 3. Initial population

For a masked Reaction Sequence:

1. Select a Reactant Combination Set, weighted by its Cartesian size.
2. Select one Reactant row independently from each pool in that set.
3. Append the existing internal Reaction Sequence index.

For an unmasked Reaction Sequence, retain the current random-bit behaviour.

Perfectly uniform sampling over the union is not required for the first patch.
Combinations belonging to multiple sets may be sampled more frequently, but
GAmpo's existing evaluated-InChIKey cache prevents repeated evaluation of the
same product.

### 4. Crossover and mutation

Retain the existing binary crossover and mutation. After `bin2int()`:

- accept the child unchanged if it belongs to any Combination Set;
- otherwise select the Combination Set that already accepts the most Reactant
  rows;
- replace only the incompatible Reactant rows with random rows from that set.

This is a small repair operation and avoids changing the existing chromosome
encoding.

### 5. Defensive validation

Before `react2prod()` executes a masked Reaction Sequence, verify that the
decoded Reactant rows belong to at least one complete Combination Set. Return an
invalid product if they do not.

### 6. Search-space size

For a masked Reaction Sequence, use the exact `combination_count` from the
sidecar when calculating `Total_combs`. The producer will calculate the union
size with overlaps counted once.

For an unmasked Reaction Sequence, retain the current Cartesian calculation.

## Suggested implementation boundary

A small `ReactantCombinationMask` class is sufficient. It needs three public
operations:

```python
mask.allowed(indices)       # bool
mask.sample(sid)            # Reactant indices followed by sid
mask.repair(integers)       # repaired Reactant indices followed by sid
```

Membership in a sorted `uint32` pool can use `numpy.searchsorted`, avoiding large
Python sets.

Integration points in the current `GAmpo.py` are:

1. imports and mask class near `bin2int()` / `int2bin()`;
2. GApars parsing near `# Reaction Sequence`;
3. mask loading before `gencode` construction;
4. test-mode random generation;
5. initial-population random generation;
6. repair immediately after offspring `bin2int()`;
7. defensive validation at the start of `react2prod()`;
8. masked calculation of `Total_combs`.

No changes are required in `mpo2eval.py` or the `mpo` fitness-evaluation
package.

## Acceptance tests

1. **No mask:** an existing GApars input behaves exactly as before.
2. **Two fragments:** combinations matching fragment 1 plus fragment 1, or
   fragment 2 plus fragment 2, are never generated.
3. **Swapped assignment:** both valid fragment-1/fragment-2 assignments can be
   generated.
4. **Overlapping hits:** a combination belonging to multiple Combination Sets
   remains valid and is not evaluated twice.
5. **Three fragments:** all supplied valid permutations can be sampled and no
   same-fragment assignment is introduced.
6. **Mutation/crossover:** every repaired child passes the mask.
7. **Repeated Reactant:** `r1+r2+r1+r3:p1` has one chromosome entry for `r1`
   and uses it twice.
8. **Incorrect sidecar:** mismatched Reaction Sequence, Reactants, row counts,
   checksums or out-of-range indices fail before the GA starts.
9. **Branch filtering:** `--branches` associates each sidecar with the correct
   selected Reaction Sequence.

## Out of scope for the minimal patch

- Changing the MPO fitness functions or docking integration.
- Replacing GAmpo's binary chromosome.
- Exact uniform sampling over overlapping Combination Sets.
- Generating the masks inside GAmpo.
- Materialising every permitted combination.

