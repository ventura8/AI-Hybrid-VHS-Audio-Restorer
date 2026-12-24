"""The app's own send-only Better Stack ingestion credentials, public on purpose.

Every copy of the app reports with these two values (`modules/better_stack.py`), so they cannot be secret. Better Stack
ships the same kinds in web pages: a Logs source token and the public key of an Errors DSN. They add records to this
project's two sources; the app only ever POSTs with them. The known cost is that anyone can send junk with them. Replace
them here when that happens (`docs/better_stack.md`). An API token can read and change the account: never put one here.
"""

PUBLIC_INGESTION = {
    "BETTERSTACK_LOG_TOKEN": "",
    "BETTERSTACK_ERROR_KEY": "",
}
