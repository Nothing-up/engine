"""Layer `corpus` of the 5-layer Thorp architecture."""

from __future__ import annotations

from nothingup.kernel import protocols as _protocols


def _tokeniser_mod():
    from nothingup.corpus import tokeniser

    return tokeniser


def _shards_mod():
    from nothingup.corpus import shards

    return shards


def _manifest_mod():
    from nothingup.corpus import manifest

    return manifest


def _sources_mod():
    from nothingup.corpus import sources

    return sources


def _turns_mod():
    from nothingup.corpus import turns

    return turns


def _teacher_traces_mod():
    from nothingup.corpus import teacher_traces

    return teacher_traces


def _admission_mod():
    from nothingup.corpus import admission

    return admission


def _cleaning_mod():
    from nothingup.corpus import cleaning

    return cleaning


def _library_mod():
    from nothingup.corpus import library

    return library


def _corpus_digest_mod():
    from nothingup.corpus import corpus_digest

    return corpus_digest


def _tokeniser_bpe_mod():
    from nothingup.corpus import tokeniser_bpe

    return tokeniser_bpe


def _sources_base_mod():
    from nothingup.corpus.sources import base

    return base


def _sources_gutenberg_mod():
    from nothingup.corpus.sources import gutenberg

    return gutenberg


def _sources_bulk_mod():
    from nothingup.corpus.sources import bulk

    return bulk


def _marks_mod():
    from nothingup.corpus import marks

    return marks


_protocols.register_hook("tokeniser_mod", _tokeniser_mod)
_protocols.register_hook("shards_mod", _shards_mod)
_protocols.register_hook("manifest_mod", _manifest_mod)
_protocols.register_hook("sources_mod", _sources_mod)
_protocols.register_hook("turns_mod", _turns_mod)
_protocols.register_hook("marks_mod", _marks_mod)
_protocols.register_hook("teacher_traces_mod", _teacher_traces_mod)
_protocols.register_hook("admission_mod", _admission_mod)
_protocols.register_hook("cleaning_mod", _cleaning_mod)
_protocols.register_hook("library_mod", _library_mod)
_protocols.register_hook("corpus_digest_mod", _corpus_digest_mod)
_protocols.register_hook("tokeniser_bpe_mod", _tokeniser_bpe_mod)
_protocols.register_hook("sources_base_mod", _sources_base_mod)
_protocols.register_hook("sources_gutenberg_mod", _sources_gutenberg_mod)
_protocols.register_hook("sources_bulk_mod", _sources_bulk_mod)


def _wing_lists_mod():
    from nothingup.corpus import wing_lists

    return wing_lists


_protocols.register_hook("wing_lists_mod", _wing_lists_mod)
