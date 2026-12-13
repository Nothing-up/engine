"""A run's checkpoint on a phone's chips: Apple's Core AI and Google's LiteRT (26 November 2026).

Justin: "let's use Core AI and also make sure we're using whatever is anticipated to be Google's long term Android
version". The plan is ships/plans/device-chips-core-ai-litert-plan-2026-11-26.md; this package is its job 1.

    hull.py      the hull written for a converter: plain operations, fixed sizes, batch 1. Imports torch and numpy
                 only, so it runs inside a converter's own environment.
    describe.py  the training side: reads a built GPTExt into the plain description hull.py takes, refusing by
                 name what hull.py does not build, and holds hull.py to GPTExt before anything is converted.
    export.py    the training side of `thorp export coreai|litert`: writes the description and the parity readings,
                 then runs convert.py in the converter's environment.
    convert.py   the converter side: builds the graphs, converts them, runs them, and writes report.json.
    litertlm.py  the Android package (job 6): the hull in LiteRT-LM's own shape, converted and packaged as a
                 .litertlm with its metadata, state declarations and tokeniser, and checked in LiteRT-LM's runtime.

Nothing here imports the rest of thorp, so the converter environments need only this folder on the path.
"""
