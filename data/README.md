# Source data

Everything here is derived from twenty curated SBML models downloaded from BioModels, and from a
per-model manifest that records, for each state variable, the deposited right-hand side written in
the dynamic species alone.

| | |
| --- | --- |
| Source | https://www.biomodels.org/model/download/&lt;model id&gt;, one file per model |
| Version | `MANIFEST.json -> manifest_hash` = `593e745c4bed98659ea0a8b84efa70644ce796f19121e8d8102f99f5fa5668f4` |
| Retrieved | 2026-07-23 and 2026-07-25, per file, in `models/PROVENANCE.json` |
| Licence | The RDF annotation of `BIOMD0000000003`, `079`, `114`, `156` and `292` records CC0 1.0. The other fifteen files carry no licence annotation; check biomodels.org before redistributing them. |

## Layout

```text
models/                 the twenty SBML files exactly as downloaded, unmodified
models/PROVENANCE.json  per file: download URL, sha256, byte count, retrieval date,
                        curation status, stratum
models.json             the per-model manifest: stratum, horizon, dynamic and boundary
                        species, and per equation the deposited right-hand side, its
                        kinetic class, and its size measures
MANIFEST.json           sha256, byte count and dimensions for every file here
build_manifest.py       regenerates MANIFEST.json
verify_manifest.py      checks this directory against MANIFEST.json
```

`models.json -> models[]` carries one entry per model: `model_id`, `stratum`, `name`, `domain`,
`kinetics_label`, `stop` and `time_unit` (the per-model integration horizon, with
`horizon_provenance` naming where it came from), `sha256` and `sbml_path` for the SBML file,
`n_equations`, `dynamic_species`, `boundary_species`, and `equations[]`. Each equation carries
`variable`, `kinetic_class` (`mass_action` or `saturating`), `deposited_rhs`, `denominator_species`,
and the size measures `weighted_size`, `node_count`, `depth`, `distinct_variables` and
`constant_count`. `models.json -> totals` holds the counts.

**`deposited_rhs` is a derived expression, not a field of the SBML.** Someone substituted out the
assignment rules and the boundary species to obtain a closed right-hand side in the dynamic species
alone. The derivation has been tested against the SBML integrated with roadrunner and reports the agreement per model per state variable.

## Verification

The hashes in `MANIFEST.json` are what every stored result was computed from. Check them before an
investigation that will produce a stored number:

```bash
.venv/bin/python data/verify_manifest.py
```

**A changed hash makes every stored result computed from that file a prior, not evidence.** Record the new version.

`build_manifest.py` regenerates `MANIFEST.json` and is the only writer of it. Its `dimensions`
block counts, per SBML file, species, boundary species, parameters, reactions, assignment rules,
rate rules, algebraic rules, events, initial assignments, compartments and function definitions, so
a file substituted for another is caught by more than its hash. It also records, per SBML file,
whether the hash agrees with the one in `models/PROVENANCE.json`
(`provenance_sha256_matches`); all twenty agree.

## What is not here

- **No fetch or convert script.** The twenty files were retrieved by hand on the dates in
  `models/PROVENANCE.json` and are pinned by hash; there is no command that rebuilds this directory
  from BioModels. Re-retrieving a model and finding a different hash is a data version change, not
  a repair.
- **No trajectories.** Nothing here is simulated data. Synthetic trajectories are generated and never written back here.
- **Stratum B is present and out of scope.** Ten of the twenty models are stratum B. Goals cover stratum A only; the stratum B files are pinned here so that the manifest covers
  the directory, not because any current investigation reads them.
- **No initial conditions beyond the SBML.** Every initial concentration comes from the SBML file itself.
