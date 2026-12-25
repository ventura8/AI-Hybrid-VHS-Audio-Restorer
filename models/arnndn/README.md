# RNNoise Pre-Trained Models Provenance & Licensing

The models bundled in this directory are community pre-trained RNNoise model
weights sourced from the
[GregorR/rnnoise-models](https://github.com/GregorR/rnnoise-models)
repository:

- **`cb.rnnn`** (Conjoined Burgers)
  - Upstream Path: `conjoined-burgers-2018-08-28/cb.rnnn`
  - Upstream Date: 2018-08-28
  - SHA-256: `f1357c4e5be9dee8467bead486dfced2d75b640c26ad0b594fa7f102322371d9`
- **`bd.rnnn`** (Beguiling Drafter)
  - Upstream Path: `beguiling-drafter-2018-08-30/bd.rnnn`
  - Upstream Date: 2018-08-30
  - SHA-256: `ae3f7411e1e6a884f839a4a145c394408398f09854dbc1216ee02faafc98a17b`
- **`sh.rnnn`** (Somnolent Hogwash)
  - Upstream Path: `somnolent-hogwash-2018-09-01/sh.rnnn`
  - Upstream Date: 2018-09-01
  - SHA-256: `70bb6685eb0c2a1d18e2918dca3fbfbd39317010b1802eb1b6ea73a92f3fdec0`

The pins are checked byte for byte (`ARNNDN_MODEL_SHA256` in
`modules/filters_arnndn.py`, `tests/unit/test_arnndn_model_pins.py`). The
files are plain ASCII, so `.gitattributes` marks `*.rnnn` binary: Git for
Windows' `core.autocrlf` used to check them out with CRLF line endings, every
model then missed its pin, and the first `arnndn_speech` run deleted it and
downloaded it again. A checkout made before that rule needs
`git checkout -- models/arnndn` after deleting the three files.

## Licensing Status

According to the upstream repository author
([GregorR/rnnoise-models README][upstream]):

> "The model files are not subject to copyright, as they are simply a dump of
> parameters obtained from an automated training process."

The underlying `rnnoise-nu` software architecture is distributed under a BSD
3-Clause license. Whether that license extends to these trained parameter files,
and whether machine-generated weights attract copyright at all, are unsettled
questions that this repository is not in a position to answer. Treat the
upstream
BSD 3-Clause terms as governing, retain the attribution above, and seek your own
advice before redistributing these files under different terms.

[upstream]: https://github.com/GregorR/rnnoise-models/blob/master/README.md
