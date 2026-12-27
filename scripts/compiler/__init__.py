"""Modular production compiler package for HakkaCL/rime-hakka.

Submodules:
  - upstream: Unified Layer-1 standard TSV loader + Layer-2 consensus helpers
  - weights:  Public HEB-V wrapper, dispersion-gated damping, W=1e8 scaling,
              and optional full-mode MT-LCRF / reading-mass calibration
  - frag:     Corpus phrase mining and strict core/frag provenance separation
  - panlex:   MC-Pivot modern-word supplement (`*_common.dict.yaml`) builder
  - gram:     Official `Rime::Grammar/1.0` `.gram` compiler & static auditor
  - render:   Deterministic `.schema.yaml`, `.dict.yaml`, and Plum 1.0/2.0 renderer
"""

from .upstream import (
    FRAG_DIALECTS,
    build_global_consensus,
    encode_rime_pron,
    encode_rime_syllable,
    load_fieldwork_word_set,
    load_standard_dialect_records,
    resolve_dialect_paths,
)

__all__ = [
    "FRAG_DIALECTS",
    "build_global_consensus",
    "encode_rime_pron",
    "encode_rime_syllable",
    "load_fieldwork_word_set",
    "load_standard_dialect_records",
    "resolve_dialect_paths",
]
