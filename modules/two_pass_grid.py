"""The stitch's sample grid: where each tape sample lands in the output and in a scene's render.

Two-pass joins scenes rendered in groups, each group's render read through its own pieces (`Group.pieces`: a padded
piece starting `offset - lo` tape samples from the tape's position in the render). When the render's rate is not the
tape's (`k = rate_out / rate_in` not 1), rounding each read's start and stop on its own piece's shift gave counts that
depend on the piece: consecutive scenes and the two sides of a seam disagreed by a sample, the blend was trimmed to the
shorter side, and the stitched track drifted short of the tape.

Every boundary is now one number, `round(tape_sample * k)`, the same for every scene: a span `[start, stop)` of tape
writes exactly `out_pos(stop) - out_pos(start)` samples, so the output tiles `[0, round(total * k))` exactly and both
sides of a seam hold the same count. Within a scene the render is read from a fixed anchor, the scene start's own
rounding through its piece, so a scene's blocks follow each other in the render without a skipped or repeated sample.
At equal rates `out_pos` is the identity and the anchor the piece's shift: the reads are the ones before, byte for byte.
"""


def out_pos(tape, rate_in, rate_out):
    """The output sample of tape sample `tape`: `round(tape * k)`."""
    return int(round(tape * rate_out / rate_in))


def render_span(shift, scene_start, span, rates):
    """`(first, count)` in the render of tape span `span = (start, stop)` of a scene starting at `scene_start`, its
    piece `shift` tape samples from the render's start; `rates` is `(rate_in, rate_out)`.

    `count` is the output grid's (`out_pos(stop) - out_pos(start)`); `first` is that grid's position plus the scene's
    anchor, the rounding of its start through the piece less its rounding on the output grid.
    """
    rate_in, rate_out = rates
    anchor = out_pos(shift + scene_start, rate_in, rate_out) - out_pos(scene_start, rate_in, rate_out)
    first = out_pos(span[0], rate_in, rate_out)
    return first + anchor, out_pos(span[1], rate_in, rate_out) - first
