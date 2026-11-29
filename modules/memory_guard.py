"""Out-of-memory failures in a batch child end the file instead of skipping a stage.

A stage that fails is skipped and the restoration goes on: on a solo run that is the designed
fallback (a capture the host cannot hold twice is left without its depop, say). In a batch the
same failure means the other jobs held the memory, and a skipped stage made the file's output
differ from its solo run: on 2026-11-29 eight neural jobs on a 61.6 GB host failed six tapes and
shipped a seventh without its plosive tamer. The batch marks its children with `BATCH_CHILD_ENV`;
in one, `reraise_in_batch` re-raises an out-of-memory failure so the file fails, and the parent
restores it again on its own (`restore_audio_hybrid`).
"""

import os

BATCH_CHILD_ENV = "AI_RESTORE_BATCH_CHILD"

# How the allocators say it: numpy ("Unable to allocate"), torch on the CPU ("DefaultCPUAllocator:
# not enough memory") and on CUDA ("CUDA out of memory"), Rust's cathar ("memory allocation of N
# bytes failed"), and the CUDA runtime's error name.
_MARKERS = ("out of memory", "not enough memory", "unable to allocate", "memory allocation of", "cudaerrormemoryallocation")


def in_batch_child():
    """Whether this interpreter restores one file of a parallel batch."""
    return os.environ.get(BATCH_CHILD_ENV) == "1"


def _texts(exc):
    """The exception's message and a subprocess's captured output, then its cause's."""
    seen = 0
    while exc is not None and seen < 4:
        yield str(exc)
        yield str(getattr(exc, "output", "") or "")
        exc, seen = exc.__cause__ or exc.__context__, seen + 1


def is_out_of_memory(exc):
    """Whether the failure is an allocation the host or the GPU refused."""
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return True
    return any(marker in text.lower() for text in _texts(exc) for marker in _MARKERS)


def reraise_in_batch(exc):
    """Re-raises `exc` when it is an out-of-memory failure inside a batch child; returns otherwise."""
    if in_batch_child() and is_out_of_memory(exc):
        raise exc
