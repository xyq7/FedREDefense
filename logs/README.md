# W&B run records

[Run IDs, timestamps and metrics (CSV)](wandb-extract.csv)

This extract preserves the original `startedAt` values from `wandb-metadata.json` and the Unix `_timestamp` values (seconds) and metrics from `wandb-summary.json`. The start times have no explicit time zone suffix. Blank cells indicate absent fields. `NaN` appears as recorded by W&B.

Each run ID matches a log directory. The CSV omits launch arguments, usernames and machine details.
