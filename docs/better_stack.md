# Better Stack diagnostics

The app reports errors and usage counts to its developer, so that bugs
and crashes can be found and shown to be fixed. Reporting is on by
default since v1.5.2 in the release packages. A source checkout has no keys
and [reports nothing](#the-apps-own-keys). The first run prints a short
notice before it sends anything; the text interface shows it as a page.
CI, pytest and the help command send nothing. Local console and file logs do
not depend on it.

## Turn it off

Do one of these. Either one wins over every other setting.

- Set the environment variable `AI_RESTORE_DIAGNOSTICS=0`. `false`, `off`
  and `no` work too, and so does any other word the app does not know as
  "on". This lets you opt out before the first run.
- Put `"enabled": false` in `~/.ai-restore/betterstack.json`, in your user
  folder (`C:\Users\<you>\.ai-restore` on Windows):

```json
{
  "enabled": false
}
```

A settings file that cannot be read counts as opted out. When reporting is
off, the app sends nothing, prints no notice and creates no installation
id. Restart the app after a change.

## What leaves the machine

Every record carries the app version, the OS family, the configured mode,
the two-pass switch, the process role, a random id for the run and the
[installation id](#the-installation-id).

| Record | Fields |
| --- | --- |
| `run_started`, `run_finished` | exit status |
| `batch_finished` | files, failed files, seconds |
| `file_restored` | seconds |
| `output_exists`, `input_missing`, `source_skipped` | none |
| `retry_alone` | files retried alone |
| `two_pass_finished` | the counts below |
| `failure` | stage, error type, error number, event id, bug id |
| `step_failed` | the same, for a step whose file was still delivered |

An error report adds the names and line numbers of the app's own functions
that led to the error.

The error number (since v1.6.0) is the operating system's or a failed
command's exit code, 0 without one. It tells a full disk (28, or 228 from
FFmpeg) from a bug.

Never sent: audio, video, file names, folders, error messages, command
lines, local variables, user or computer names, raw logs. Every value is a
number, a random id, the version, or a word from a fixed list in the code.
The service sees the sender's IP address, as any web server does.

The parent emits `run_started`, `batch_finished` and `run_finished`. Use
the batch totals for final file counts: a file attempt can fail and later
succeed on retry. Processing time excludes console input.

`two_pass_finished` counts what a two-pass file shipped:

- `regions_planned_hiss_light`, `regions_planned_hiss`,
  `regions_planned_hiss_deep`, `regions_planned_apl` and
  `regions_planned_cathar`: regions taken from each planned version.
- `regions_safe`: regions that kept the single pass.
- `regions_other`: regions from any other candidate.
- `fallbacks`: steps that failed, so the single pass stood in.
- `candidates_failed`: whole-tape versions that failed and were left out.
- `repairs_kept`: repairs that passed their check in the source of the
  planned versions. They reach the output only in the planned regions.

Each failed step (at most eight a file) also sends a `step_failed` record
and an error report of level `warning`, stage `two_pass`. Without them a
bug that the single pass stands in for would only be a number.

A region is a group of alike scenes, the unit the gate decides on. A tape
restored in a single pass sends no such record.

The parent can also report a batch worker that exited with a recognized
native fault, such as a Windows access violation or a Unix segmentation
fault. This reports only a fixed category and the batch stage. It never
uploads a crash dump or invents a traceback. Cancellation and ordinary
nonzero exit codes do not trigger this report. A standalone process that
crashes before it can send a report has no parent observer.

## The installation id

`~/.ai-restore/installation.json` holds a random UUID and the version that
created it (`first_seen_version`). The id is not derived from the hardware,
the user name or a path. It lets the developer count how many installations
a bug still hits in each release.

- Runs and batch children on one user account share the id.
- To reset it, delete `installation.json`. The next run creates a new id
  and prints the notice again.
- If the folder cannot be written, the run uses an id of its own, sends
  `persistent: false`, and prints the notice each time.

## See whether a bug is fixed

Errors are grouped by stage, error type, the innermost three app
functions and the function that raised (`fingerprint`). The shared code
that starts and times every command is left out of the three
(`PLUMBING`): with it, every failed command would be one group. Line
numbers stay out, so one bug keeps its
group from release to release. `bug_id` is a short hash of the same names.
It is on the error and on the `failure` log record.

The installation id is the error's user id, so the affected-users count of
a group is its number of installations. A bug is fixed when its group stops
appearing in releases after the fix while those releases do report
`run_started`. A renamed function starts a new group.

## The app's own keys

The app reports with two send-only keys: the Logs source token and the key
of the Errors DSN. They are private: not in the source, the history, these
documents or a build log. `modules/better_stack_ingest.py` holds the two
names with blank values, and a blank value turns its channel off.

- The release packages (`.deb`, `.rpm`, `.pkg`, Windows `.exe`) carry the
  keys, so an installed app reports by default.
- A source checkout or a source archive has none. It sends nothing, prints
  no notice and creates no installation id, unless you supply keys of your
  own as below.

Private does not mean secret from a user of the app. **Anyone can extract
the two keys from an installed package**, because the app has to send them.
Keeping them out of the repository stops search engines and token scanners
from finding them, nothing more. With them someone can send junk records:
the data gets noisy and the source's quota can be used up. They cannot
read, change or delete anything. Treat unexpected records with doubt. Never
put a team API token in their place: that one can read and change the
account.

### How a package gets them

- The repository secrets `BETTERSTACK_LOG_TOKEN` and
  `BETTERSTACK_ERROR_KEY` hold the values. In
  `.github/workflows/release.yml` only the three build steps receive them,
  as environment variables.
- Each `scripts/package_*` script exports the commit into a staging folder
  and runs `python -m scripts.release_ingestion_keys write` on that copy
  before it packs. No tracked file changes, no command line holds a value
  and none is printed.
- A tag build with a missing key stops there. A dry run or a local build
  without keys warns and makes a package that does not report. A malformed
  key (anything but ASCII letters and digits) always stops the build.
- `python -m scripts.release_ingestion_keys check` then opens every
  finished package and requires both keys, without printing them.
- `tests/unit/test_release_ingestion_keys.py` fails when the source values
  are not blank, or when a tracked file holds something shaped like a key
  near those names.

The smoke tests of the packages run with `CI` set, so they send nothing.

To replace the keys, issue new ones in Better Stack, update the two secrets
and release. Copies of older versions then stop reporting, which does not
affect their restorations.

### Report to your own sources

To report to your own sources, set `AI_RESTORE_BETTERSTACK_LOG_TOKEN` and
`AI_RESTORE_BETTERSTACK_ERROR_KEY`, or the same names without
`AI_RESTORE_` in the settings file. The environment wins over the file, and
the file over the app's values. An empty value turns that channel off. The
destinations are fixed in `modules/better_stack.py`.

## Check delivery

Use `AI_RESTORE_DIAGNOSTICS_TEST=1` for a verification run. Check the
`verification` environment in Errors and Logs. Remove the variable for
production. The tuning and confirmation scripts start the app with
reporting off, so their renders never count as use.

Delivery runs on its own thread with a bounded in-memory queue. A full
queue drops reports. A failed connection or HTTP error stops delivery to
that destination for the current run. Exit waits up to two seconds. Reports
can be lost on a crash or during a network outage. Nothing is spooled to
disk.
