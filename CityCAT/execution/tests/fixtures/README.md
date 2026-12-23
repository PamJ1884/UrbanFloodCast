# Synthetic CityCAT log fixtures

All files are synthetic and written with CRLF line endings, as CityCAT
writes them. Line formats copy real CityCAT logs (Stockbridge legacy build,
Box experiments). `prompt_example.log` uses the timestamps from the task
specification.

| File | Case |
|---|---|
| `prompt_example.log` | normal run, long raster generation |
| `midnight_rollover_full_dates.log` | outputs crossing midnight with full dates |
| `midnight_rollover_time_only.log` | `Simulation Solution Created 00:01:10` after 23:59 (date must be inferred) |
| `incomplete_run.log` | log stops after T2 of 25 expected outputs |
| `missing_entries.log` | solution set-up, building and green-area lines absent; T1 absent |
| `invalid_timestamps.log` | impossible dates/times and text in place of a time |
| `non_monotonic.log` | backwards step and a duplicated output line |
| `frequency_60s.log`, `frequency_90s.log` | other output frequencies (`T1_1.5min` naming) |
| `stale_previous_day.log` | log from the day before the runner launch |
| `other_run_files.log` | output names of a different rainfall ID |
| `mixed_run_entries.log` | entries of this run interleaved with one entry of another rainfall ID (`R7_C1_T1`) |
| `unrecognised_events.log` | **hypothetical** `Loading mesh` / `Mesh loaded` lines (not observed in any real log) to test reporting of unknown events |
