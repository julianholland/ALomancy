# Fix common start-up errors

This page lists the errors ALomancy raises at start-up about
[`general.start_from`](../reference/configuration/general.md#start_from) and the
initial dataset, with their cause and fix. Look up the start of the error
message in the first column.

| Error message (start) | Cause | Fix |
|---|---|---|
| `general.start_from.<key> must be a path or a list of paths` | An empty list, or an entry that isn't a path | Give one path or a non-empty list of paths. |
| `general.start_from.train_xyz and test_xyz must be given together` | Only one of the pair | Add the other, or use `xyz` for files to be split. |
| `Unknown general.start_from key(s)` | Typo | Allowed keys: `train_xyz`, `test_xyz`, `xyz`, `database`, `metadata_map`. |
| `general.start_from.metadata_map only applies to xyz imports` | `metadata_map` with `database` or a cold start | Remove `metadata_map`; databases already use ALomancy's keys. |
| `Could not find DFT labels for N structure(s)` | Energy or forces under an unrecognised key | Name the keys with `start_from.metadata_map.energy` / `.forces` (see [Map the labels of xyz files](start_from_existing_data.md#map-the-labels-of-xyz-files)). |
| `No test set could be formed from general.start_from.xyz` | Single file, all structures `"external"` | See [A single file with no usable `config_type`](../explanation/train_test_split.md#a-single-file-with-no-usable-config_type). |
| `No ALomancy database at ...` | `database` path wrong | Point at the `global_database` directory itself, for example `../run/results/global_database`. |
| `... is this run's own database` | `database` is the current run's `db_path` | Point at the *former* run's database, or restart the current run. |
| `A cold start needs an 'initialization' section` | No `start_from` and no `initialization` section | Add `initialization: {}` (defaults) or set `general.start_from`. |
| `Config uses removed key(s)` | Old keys | See [Migrate from the removed keys](start_from_existing_data.md#migrate-from-the-removed-keys). |
