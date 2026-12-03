"""A WAV file's bytes with the PEAK chunk's timestamp zeroed, for byte-identity tests across separate writes.

libsndfile stamps a float WAV's PEAK chunk with the second it was written, so two writes of the same samples a second
apart differ in those four bytes only; everything else (the header, the peaks, every sample) must match.
"""

from pathlib import Path


def stable_bytes(path):
    """The file's bytes with each PEAK chunk's timestamp (bytes 12-15 of the chunk) set to zero."""
    data = bytearray(Path(path).read_bytes())
    at = data.find(b"PEAK", 12)
    if at >= 0:
        data[slice(at + 12, at + 16)] = bytes(4)
    return bytes(data)
