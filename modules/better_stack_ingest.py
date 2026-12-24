"""The app's own send-only Better Stack ingestion keys: blank here, filled in the release packages only.

The repository is public, so the values never enter it. The release workflow holds them as repository secrets and
`scripts/release_ingestion_keys.py` writes them into the packaged copy of this file, never into a checkout. A blank value
turns its channel off, so a source checkout reports nothing unless the user supplies keys of their own. Never fill these
in, not even for a test (`docs/better_stack.md`, "The app's own keys").
"""

INGESTION = {
    "BETTERSTACK_LOG_TOKEN": "",
    "BETTERSTACK_ERROR_KEY": "",
}
