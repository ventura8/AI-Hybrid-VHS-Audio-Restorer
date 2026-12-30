"""The full-screen text interface: a queue, a run in a child process, its progress and its results.

`gate` decides whether this terminal can show it, `launch` runs it and says when the plain console must take over,
`runner` runs `restore_audio_hybrid.py` as a child, so no audio code is loaded here and no output changes.
"""
