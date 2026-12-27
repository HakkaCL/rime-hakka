"""Modular production compiler package for HakkaCL/rime-hakka.

Submodules:
  - upstream: Unified Layer-1 standard TSV loader + Layer-2 consensus helpers
  - weights:  Public HEB-V wrapper, dispersion-gated damping, W=1e8 scaling,
              and full-mode Step-2 MC-Pivot prior / Reading-Mass calibration
  - crf:      Prior-regularized Multi-Task Lattice CRF (MT-LCRF) L-BFGS-B engine
  - frag:     Corpus phrase mining and strict core/frag provenance separation
  - panlex:   3-stage MC-Pivot modern-word supplement, Traditional variant
              borrowing, and dialect-closed wenbai refinement helpers
  - hpylm:    Three-Tier Hierarchical Pitman-Yor LM & `.gram` exporter
  - gram:     Official `Rime::Grammar/1.0` `.gram` compiler & static auditor
  - render:   Deterministic `.schema.yaml`, `.dict.yaml`, and Plum 1.0/2.0 renderer
"""

from .panlex import (
    WenbaiRule,
    apply_wenbai_to_common,
    build_borrowed_variant_entries,
    load_variant_borrow,
    load_wenbai_rules,
)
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
    "WenbaiRule",
    "apply_wenbai_to_common",
    "build_borrowed_variant_entries",
    "build_global_consensus",
    "encode_rime_pron",
    "encode_rime_syllable",
    "load_fieldwork_word_set",
    "load_standard_dialect_records",
    "load_variant_borrow",
    "load_wenbai_rules",
    "resolve_dialect_paths",
]
