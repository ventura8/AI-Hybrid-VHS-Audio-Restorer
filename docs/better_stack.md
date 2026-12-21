# Optional Better Stack diagnostics

Reporting is off by default. Local console and file logs work without it.
The app sends diagnostics only when you set `AI_RESTORE_DIAGNOSTICS=1`
and provide a credential for at least one channel. CI and pytest disable
reporting. The help command starts no session.

## Set up the two channels

Use ingestion credentials for this project's European Better Stack sources.
The destinations are fixed in `modules/better_stack.py`. Never use a team
API key, another application's credentials or a token in a command line.

- For analytics, set `AI_RESTORE_BETTERSTACK_LOG_TOKEN` to the Logs source
  token.
- For errors, set `AI_RESTORE_BETTERSTACK_ERROR_KEY` to the public key in
  the Errors DSN. Use the key before the at sign, without the URL.

Alternatively, put the values in `~/.ai-restore/betterstack.json` in your
user profile. Restrict access to your account. The file stays outside the
repository, installer and tape folders.

```json
{
  "enabled": true,
  "BETTERSTACK_LOG_TOKEN": "",
  "BETTERSTACK_ERROR_KEY": ""
}
```

Set `AI_RESTORE_DIAGNOSTICS=1` for the process that launches the app.
Remove it or set it to `0` to turn off both channels. In the file,
`"enabled": false` disables both even if environment credentials exist.
An empty channel variable disables just that channel. Restart the app
after a change.

## What leaves the machine

The app reports the version, OS family, configured mode, two-pass switch,
process role and a random identifier per process. No audio, video, tape
names, paths, command arguments, exception text, local variables, user
identifiers or raw logs are included. Network requests expose the sender's
IP address to the service.

The parent emits `run_started`, `batch_finished` and `run_finished`.
Use the batch totals for final file counts. Processing time excludes
console input. The exit status distinguishes a successful run from a
failed or empty one. A `retry_alone` event counts solo retries.

File attempts report `file_restored` with elapsed seconds, `output_exists`,
`input_missing` or `source_skipped`. Failures include the stage, a
fixed exception category and an event ID shared with Errors. Errors adds
application module names, function names and line numbers. An attempt can
fail and later succeed on retry. Count attempts separately from batches.

The parent can also report a batch worker that exited with a recognized
native fault, such as a Windows access violation or a Unix segmentation
fault. This reports only a fixed category and the batch stage. It never
uploads a crash dump or invents a traceback. Cancellation and ordinary
nonzero exit codes do not trigger this report. A standalone process that
crashes before it can send a report has no parent observer.

## Check delivery

Use `AI_RESTORE_DIAGNOSTICS_TEST=1` for a verification run. Check the
`verification` environment in Errors and Logs. Remove the variable for
production. The dashboard separates the environments. An error key alone
cannot populate the analytics charts.

Delivery uses a bounded in-memory queue. A full queue drops reports.
A failed connection or HTTP error stops delivery to that destination for
the current run. Exit waits up to two seconds. Reports can be lost on a
crash or during a network outage. Nothing is spooled to disk.
