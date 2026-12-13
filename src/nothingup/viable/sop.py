"""The control-token taxonomy for the ship builder, seeded into `library.control_token_classes` and
`library.control_tokens` (9 November). The tables are made lazily with checkfirst (the taxonomy is code-defined and
static, and creating them on every request was taking seconds and locking them), then served from memory.

17 November (Justin: "all sop tables should be deprecated and deleted"): the SOP register this module once held
(`s5.sop_versions`, `thorp sop seed|list|show|check`, the gate's standard checks) is deleted; the charters
replaced the SOP on 14 November, and a voyage's historical `sop` label stays in its spec's own JSON.

"""
# ---------------------------------------------------------------- control tokens (9 November)

CONTROL_CLASSES: tuple[dict, ...] = (
    {"key": "boundary", "name": "Boundary", "is_special": True, "ordinal": 0,
     "about": "the model's own sequence specials: the start and end of a text, padding, and the unknown piece. "
              "They are SentencePiece's specials, not user-defined pieces; selecting the class controls their use, not the vocabulary."},
    {"key": "separator", "name": "Separator", "is_special": False, "ordinal": 1,
     "about": "delimiters between documents, fields or examples."},
    {"key": "argument", "name": "Argument", "is_special": False, "ordinal": 2,
     "about": "the premise and the conclusion of a logical argument."},
    {"key": "dialogue", "name": "Dialogue", "is_special": False, "ordinal": 3,
     "about": "the question and the answer of a turn."},
)

CONTROL_TOKENS: tuple[dict, ...] = (
    {"key": "bos", "symbol": "<s>", "class_key": "boundary", "ordinal": 0,
     "about": "the start of a text (SentencePiece BOS)."},
    {"key": "eos", "symbol": "</s>", "class_key": "boundary", "ordinal": 1,
     "about": "the end of a text (SentencePiece EOS)."},
    {"key": "pad", "symbol": "<pad>", "class_key": "boundary", "ordinal": 2,
     "about": "padding (SentencePiece PAD)."},
    {"key": "unk", "symbol": "<unk>", "class_key": "boundary", "ordinal": 3,
     "about": "the unknown piece (SentencePiece UNK)."},
    {"key": "sep", "symbol": "<|sep|>", "class_key": "separator", "ordinal": 4,
     "about": "the boundary between documents or fields."},
    {"key": "end", "symbol": "<|end|>", "class_key": "separator", "ordinal": 5,
     "about": "the end of a record or example."},
    {"key": "premise", "symbol": "<|premise|>", "class_key": "argument", "ordinal": 6,
     "about": "opens the premise of an argument."},
    {"key": "conclusion", "symbol": "<|conclusion|>", "class_key": "argument", "ordinal": 7,
     "about": "opens the conclusion of an argument."},
    {"key": "question", "symbol": "<|question|>", "class_key": "dialogue", "ordinal": 8,
     "about": "opens a question."},
    {"key": "answer", "symbol": "<|answer|>", "class_key": "dialogue", "ordinal": 9,
     "about": "opens an answer."},
)


def control_catalog() -> dict:
    """The static control-token taxonomy served directly from memory (`library.control_tokens` tables dropped)."""
    by_class: dict[str, list[dict]] = {}
    for t in CONTROL_TOKENS:
        by_class.setdefault(t["class_key"], []).append({"key": t["key"], "symbol": t["symbol"], "about": t["about"]})
    return {
        "classes": [
            {
                "key": c["key"],
                "name": c["name"],
                "about": c["about"],
                "is_special": c["is_special"],
                "tokens": by_class.get(c["key"], []),
            }
            for c in CONTROL_CLASSES
        ]
    }

