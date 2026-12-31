"""The parameter and component catalogue a charter is built from (14 November 2026, ships/plans/charter-as-base.md §3, §4).

Justin, 14 November: "would anything need to be rolled into the base for the 300k and wouldn't the charter be the base? so
that way it's completely configurable"; "I love the component catalogue".

- A **parameter** is one thing a spec can say, at one dotted path (`model.feed_forward`): its group, kind, allowed values,
  the sizes it applies to and a gloss in plain words. `master_row` names the master charter's row (thorp/launch.py) it
  replaces. Rows are in `fleet.params`; this module is the seed the rows are first made from (`seed()`), and nothing after
  that reads it for a decision: the rows are the catalogue (S5 policy `postgres`).
- A **component** is a value of a parameter that is a built part (the `swiglu` of `model.feed_forward`), with its status
  (built / planned / refused), the backends that build it (mlx, torch), its cost and its evidence. A parameter that is a
  number or a block (`model.window`) has one component, value `set`, for "any value that turns it on". Rows are in
  `fleet.setting_options`.

A value that is JSON null in a charter version means *the key is not written to the spec*: the preset's own, or the old
hull's, applies. That is how a base spec that names no `model.layers` renders to the same spec it always was.

    uv run python -m thorp.charter_catalogue        # the catalogue in plain text
"""

from __future__ import annotations

import json
from typing import Any

SIZES = ("300k", "1m", "9m", "21m", "50m", "125m", "250m")  # 125m: the Ned Kelly flagship (19 November)  # 100m and 350m consolidated into 250m (18 November)
ON = "set"  # the one component of a number or block parameter: any value that turns the part on

GROUPS = (
    ("shape", "Shape"),
    ("mixer", "Mixer: how words share information"),
    ("feed_forward", "Feed-forward"),
    ("norm", "Normalisation"),
    ("positions", "Positions"),
    ("embeddings", "Embeddings"),
    ("depth", "Depth tools"),
    ("tokeniser", "The tokeniser"),
    ("reading", "What it reads"),
    ("optimiser", "The optimiser"),
    ("schedule", "The schedule"),
    ("teaching", "Teaching"),
    ("evaluation", "Evaluation"),
    ("standard", "The standard (carried from the retired SOP)"),
    ("run", "The run's bookkeeping"),
    ("record", "The record"),
    ("leg", "The return leg"),
)

# The five families the Charters tab shows above the groups (15 November, Justin: "consolidate these categories ... if we
# only had 5"). The groups stay: a family opens onto its old group headings, so Shape, Mixer and the rest keep their names.
FAMILIES = (
    ("hull", "Hull", "the model's shape and parts"),
    ("text", "Text", "the tokeniser and what it reads"),
    ("training", "Training", "the optimiser, the schedule and the teaching"),
    ("marks", "Marks", "evaluation and the standard"),
    ("voyage", "Voyage", "the run's bookkeeping and the return leg"),
)

# The page's identity, not a charter choice (15 November, Justin: "I don't want to see these in the page fixed").
# They stay in the record and the renderer; the Charters view omits them, so its counts are the choices it can show.
PAGE_HIDDEN = frozenset({"model.family", "model.preset"})
# retired SOP content and per-run bookkeeping, plus `retired` itself: history, not signable active parts. 16 November:
# `retired` joins them, which is how `run.sop` stops needing a signature now the SOP is not used. The rows stay: what a
# version was carried from is provenance.
ARCHIVED = {"standard", "run", "retired"}
RETIRED_SPEC_FIELDS = {"run.sop", "run.departures"}  # new chartered specs stop writing these; old specs keep them

# The five Hull parts the draft master approves (15 November): the cards on the page are these, not the raw groups.
HULL_PARTS = (
    ("shape", "Shape", ("shape",)),
    ("depth", "Depth", ("depth",)),
    ("mixing", "Mixing", ("mixer", "positions")),
    ("blocks", "Blocks", ("feed_forward", "norm")),
    ("embeddings", "Embeddings", ("embeddings",)),
)

GROUP_FAMILY = {
    "shape": "hull", "mixer": "hull", "feed_forward": "hull", "norm": "hull",
    "positions": "hull", "embeddings": "hull", "depth": "hull",
    "tokeniser": "text", "reading": "text",
    "optimiser": "training", "schedule": "training", "teaching": "training",
    "evaluation": "marks", "standard": "marks",
    "run": "voyage", "record": "voyage", "leg": "voyage",
}


def _p(key, grp, label, kind, gloss, allowed=None, path="", sizes=(), master="", fixed_null=False):
    return dict(key=key, grp=grp, label=label, kind=kind, gloss=gloss, allowed=allowed,
                spec_path=(key if path == "" else path) or None, sizes=list(sizes), master_row=master or None)


PARAMS: list[dict] = [
    # ---- shape
    _p("model.family", "shape", "model family", "enum", "The kind of network: a GPT, one stack of identical blocks.", ["gpt"]),
    _p("licence", "record", "model licence", "text",
       "The licence the weights and the harness are released under (Apache-2.0, CC-BY-NC-4.0, proprietary…); "
       "the corpus gate reads it against every source's licence, so an NC-ND source can feed only a "
       "non-commercial family.", None, path="licence"),
    _p("model.preset", "shape", "size", "enum", "The size this ship is built to; the preset gives its layers, width and heads unless a spec names them.", [*SIZES, "100m", "333m", "350m", "400m"]),
    _p("model.layers", "shape", "layers", "int", "How many blocks are stacked. Not written: the preset's.", {"min": 1, "max": 96}, master="ship.layers"),
    _p("model.width", "shape", "width", "int", "How wide each block's working space is. Not written: the preset's.", {"min": 8, "max": 4096}, master="ship.width"),
    _p("model.heads", "shape", "query heads", "int", "How many attention heads read at once. Not written: the preset's.", {"min": 1, "max": 64}, master="ship.heads"),
    _p("model.kv_heads", "shape", "key/value heads", "int", "Grouped-query attention: fewer key/value heads than query heads (0 = one per head).", {"min": 0, "max": 64}, master="ship.kv_heads"),
    _p("model.head_dim", "shape", "head size", "int", "The width of one head, decoupled from the width over the heads.", {"min": 4, "max": 512}),
    _p("model.context", "shape", "context", "int", "How many pieces the ship reads at once.", {"min": 64, "max": 65536}, master="ship.context"),
    _p("model.stretch", "shape", "the stretch", "json", "The window lengthened late in the voyage: {to, at}.", None, master="ship.stretch"),
    _p("model.backend", "shape", "backend", "enum", "Where the voyage is built: MLX on the Mac (not written), or torch on a hired CUDA box.", ["torch"]),
    _p("model.layout", "shape", "layer layout", "json", "What each layer is: a list with an entry a layer, or a block of layers and ranges ('0-3', '4'); an entry is a token mixer's name or {mixer, feed_forward, window, positions, moe, mamba, deltanet}. Overrides the model's mixer and feed_forward by layer.", None),
    _p("model.pattern", "shape", "layer pattern", "list", "A run of layers repeated over the stack, as the hybrid papers write them: [kda, kda, kda, {mixer: attention, positions: nope}].", None),
    _p("model.ffn_layout", "shape", "layer feed-forwards", "list", "One feed-forward kind a layer: gelu, swiglu, relu2, geglu, moe or none; with the layout, a layer-by-slot grid.", None),
    _p("model.core", "shape", "core", "enum", "The core the blocks are built on: today's feed-forward stack, two coupled recurrent modules at different timescales (the Hierarchical Reasoning Model), or a latent state refined by descent on a learned energy (the Energy-Based Reasoner).", ["feedforward", "hierarchical-recurrent", "energy-recurrent"], sizes=("1m", "9m", "21m", "50m"), master="ship.core"),
    _p("model.energy", "shape", "energy reasoner settings", "json",
       "The energy-based reasoner's descent: segments, steps, the truncated-gradient window, the step size, the noise, the stopping threshold, the lattice's cells, and the second-order switch.",
       None, sizes=("1m", "9m", "21m", "50m")),
    # ---- mixer
    _p("model.mixer", "mixer", "mixer", "enum", "The token mixer every layer starts as: softmax attention, a Mamba-2 state-space mixer, Gated DeltaNet, Kimi Delta Attention (kda), Log-Linear Attention (log_linear), Gated DeltaNet-2 (gdn2), attention and Mamba-2 side by side (parallel), several attention blocks in parallel (branch), or multi-head latent attention (mla, CUDA only). A layout overrides it by layer.", ["attention", "mamba2", "deltanet", "kda", "log_linear", "gdn2", "parallel", "branch", "mla"]),
    _p("model.window", "mixer", "attention window", "int", "Sliding-window attention: each piece reads only this many before it.", {"min": 1, "max": 65536}),
    _p("model.mamba", "mixer", "Mamba-2 settings", "json", "The state-space mixer's heads, d_state, d_conv and expand.", None),
    _p("model.deltanet", "mixer", "DeltaNet settings", "json", "The linear-attention mixer's heads and key/value sizes.", None),
    _p("model.mla", "mixer", "latent attention settings", "json",
       "Multi-head latent attention's sizes: kv_rank, the note each piece leaves in the cache (4 x head size); rope_dim, "
       "the part of each key that carries position (half the head size); q_rank, a squeeze on the queries (none unless "
       "set). CUDA only.", None),
    _p("model.sparse_attn", "mixer", "sparse attention", "json",
       "A cheap scorer picks which earlier pieces each piece's attention reads: {top_k, kind: token (DeepSeek: the "
       "top_k pieces) or block (MiniMax: the top_k blocks of `block` pieces, a key/value group each), index_heads, "
       "index_dim, kl_weight}. A phase's sparse: warm trains the scorer alone first. At a 4k context with a top_k "
       "near half the context it saves nothing; it earns its place from about 16k up. CUDA only.", None),
    _p("model.attn_gate", "mixer", "attention gate", "enum",
       "A learned gate on the attention output, one a channel, before the output projection. softplus (K2-Horizon §2.3): "
       "log2(1 + 2^x), 1 at init so the run starts as the base. sigmoid (gated MLA): one half at init, so the run does "
       "not start as the base; CUDA only.", ["none", "softplus", "sigmoid"]),
    _p("model.attn_sink", "mixer", "attention sink", "bool",
       "One learned number a query head: an extra place each head can put its attention when nothing in view matters. "
       "On, it starts at 0 (a new ship); a spec may give a negative start instead (-4), which barely changes a docked "
       "ship. A layer may name its own. CUDA only.", [False, True]),
    # ---- feed-forward
    _p("model.feed_forward", "feed_forward", "feed-forward", "enum", "What each block does after it has read: plain GELU at 4x, gated SwiGLU or GeGLU, squared ReLU, a mixture of experts, or nothing.", ["gelu", "swiglu", "relu2", "geglu", "moe", "none"], master="ship.ffn"),
    _p("model.ffn_ratio", "feed_forward", "feed-forward ratio", "float", "The hidden width as a multiple of the width (the hull's is 4, or 8/3 for the gated kinds).", {"min": 0.5, "max": 16}),
    _p("model.moe", "feed_forward", "mixture-of-experts settings", "json", "experts, top_k, shared_experts, the router's auxiliary-loss weight, capacity and dispatch.", None),
    # ---- normalisation
    _p("model.norm", "norm", "normalisation", "enum", "LayerNorm or RMSNorm on each sublayer's input.", ["layernorm", "rmsnorm"], master="ship.norm"),
    _p("model.qk_norm", "norm", "query/key norm", "bool", "An RMSNorm on each head's queries and keys before the dot product.", [False, True]),
    _p("model.norm_place", "norm", "where the norm sits", "enum", "Before each sublayer (pre), after it (post), or both (sandwich).", ["pre", "post", "sandwich"]),
    # ---- positions
    _p("model.positions", "positions", "positions", "enum", "How the ship knows where a piece is: learned, rotary (rope), ALiBi, PaTH Householder (path), or none.", ["learned", "rope", "alibi", "nope", "path"], master="ship.positions"),
    _p("model.rope_base", "positions", "rotary base", "float", "The base of the rotary frequencies (the hull's is 10000).", {"min": 100, "max": 10_000_000}),
    # ---- embeddings
    _p("model.embeddings", "embeddings", "embeddings", "enum", "Tied: one table reads the pieces and writes them. Untied: a table each.", ["tied", "untied"], master="ship.embeddings"),
    _p("model.embed_dim", "embeddings", "embedding size", "int", "A smaller table projected up to the width (ALBERT's factorisation).", {"min": 4, "max": 4096}),
    _p("model.biases", "embeddings", "bias terms", "enum", "The constant a layer adds to its sum: the hull has none, and no spec can change it.", ["none"], path="", master="ship.biases"),
    # ---- depth
    _p("model.loop", "depth", "loop", "int", "The stack run this many times over, the same weights each pass: depth without parameters.", {"min": 1, "max": 16}),
    _p("model.value_residual", "depth", "value residual", "bool", "Every layer after the first mixes the first layer's values into its own (ResFormer).", [False, True]),
    _p("model.unet_skips", "depth", "U-Net skips", "bool", "Skip connections from early layers to late ones.", [False, True]),
    _p("model.attn_res", "depth", "block attention residuals", "json",
       "Each layer chooses how much of each earlier block of layers to read, instead of one running sum: {block: layers "
       "in a block}, about 8 blocks in all. CUDA only.", None),
    _p("model.mhc", "depth", "manifold-constrained hyper-connections", "json",
       "DeepSeek mHC: expands the residual stream into parallel streams mixed via Birkhoff doubly-stochastic "
       "Sinkhorn-Knopp matrices (`{streams: 4, sinkhorn_iters: 20}`), bounding residual spectral norm <= 1. CUDA only.", None),
    _p("model.share", "depth", "layer sharing", "json", "Which layers share weights (MobileLLM's block-wise sharing).", None),
    # ---- the tokeniser
    _p("tokeniser.kind", "tokeniser", "tokeniser kind", "enum", "How text is cut into pieces.", ["spm-bpe", "spm-unigram", "byte-bpe", "bytes"], master="tokeniser.pieces"),
    _p("tokeniser.vocab", "tokeniser", "pieces", "int", "How many pieces the tokeniser has.", {"min": 256, "max": 262144}, master="tokeniser.pieces"),
    _p("tokeniser.byte_fallback", "tokeniser", "byte fallback", "bool", "A piece the tokeniser lacks is spelled in bytes.", [False, True], master="tokeniser.byte_fallback"),
    _p("tokeniser.split_digits", "tokeniser", "split digits", "bool",
       "One digit to a piece. It was hardcoded true until 16 November, when the 21m reading found the vocabulary holds "
       "no piece with two digits in it: 2026 is four pieces and a date pair is twenty-seven. A tool model that copies "
       "its arguments wants them merged, so this is a decision a charter signs, not a line of code.", [False, True]),
    _p("tokeniser.train_on", "tokeniser", "trained on", "text", "The list the tokeniser is trained on.", None, master="tokeniser.train_on"),
    _p("tokeniser.id", "tokeniser", "tokeniser id", "text",
       "The family's tokeniser, by id: a leg loads exactly these pieces instead of re-deriving them from its "
       "own cleaning, so a seed's weights line up and the family reads one tokeniser.", None, path="tokeniser.id"),
    _p("tokeniser.symbols", "tokeniser", "control symbols", "list", "The control marks the tokeniser declares.", None, master="tokeniser.symbols"),
    # ---- what it reads
    _p("data.recipe", "reading", "recipe", "text", "The list of books the ship reads.", None, master="reads.recipe"),
    _p("data.passes", "reading", "passes", "int", "How many times it reads the recipe.", {"min": 1, "max": 100000}, master="reads.passes"),
    _p("data.order", "reading", "order", "enum", "The order it reads in.", ["shuffled", "sequential", "curriculum"], master="reads.order"),
    _p("data.clean", "reading", "clean", "text", "How the text is cleaned before it is read.", None, master="reads.clean"),
    _p("data.megashards", "reading", "packed shards", "text", "The packed token shards the ship reads, by path or bucket address.", None),
    _p("data.megashards_prefix", "reading", "shard prefix", "text", "Where the pack sits inside its store.", None),
    _p("data.licence", "reading", "data licence", "text", "The licence class of what is read; the run is bound by it.", None),
    _p("data.refuse", "reading", "refuses", "list", "Lists the ship must never read.", None, master="reads.refuse"),
    _p("data.stages", "reading", "stages", "list", "The recipe in stages, each its own list and passes.", None),
    _p("data.mix", "reading", "mix", "json", "How stages are read together (false, true, or 'rows'), or a wing-weight dict/list of megashard pack URIs/paths for mixed streaming.", None),
    _p("data.opt_in", "reading", "opt-in note", "text", "The note a voyage carries for reading beyond the standard recipe.", None),
    _p("data.turns", "reading", "turns", "json", "The turn format the voyage was taught.", None),
    _p("data.first", "reading", "first", "text", "A list read first.", None),
    _p("data.first_repeats", "reading", "first repeats", "int", "How many times the first list repeats.", None),
    _p("data.search", "reading", "search mix", "json", "The generated, verifiable search tasks the ship trains on — ARC, Sudoku, mazes — and their weights. Tasks, not text: the corpus ceiling does not apply.", None, master="reads.search"),
    # ---- the optimiser
    _p("phases", "schedule", "phases", "json", "The training phases: how far each runs, its schedule, window and settings.", None),
    _p("optim.name", "optimiser", "optimiser", "enum", "The optimiser.", ["adamw", "adamw+muon"], master="training.optimiser"),
    _p("optim.lr", "optimiser", "learning rate", "float", "The peak learning rate.", {"min": 1e-6, "max": 1}, master="training.lr"),
    _p("optim.betas", "optimiser", "betas", "list", "AdamW's two averaging rates.", None, master="training.betas"),
    _p("optim.weight_decay", "optimiser", "weight decay", "float", "How hard weights are pulled to zero.", {"min": 0, "max": 1}, master="training.weight_decay"),
    _p("optim.grad_clip", "optimiser", "grad clip", "float", "The largest gradient norm a step may take.", {"min": 0, "max": 100}, master="training.grad_clip"),
    _p("optim.precision", "optimiser", "precision", "enum", "The number format of the arithmetic.", ["bf16", "fp32", "fp16"], master="training.precision"),
    _p("optim.fp8", "optimiser", "FP8 matmuls", "bool",
       "The layers' matrix products in 8-bit floats on an Ada or Hopper card (torchao); the weights, the optimiser and "
       "every other sum stay as `precision` says. A side not a multiple of 16 stays bf16.", [False, True]),
    _p("optim.batch_tokens", "optimiser", "batch", "int", "Tokens a step reads.", {"min": 256, "max": 16_777_216}, master="training.batch"),
    _p("optim.micro_batch", "optimiser", "micro-batch", "int",
       "Tokens one micro-step reads when the step's gradient is accumulated over several: the effective batch "
       "(batch_tokens) and the step count are unchanged, only the memory a step needs falls. Absent or null: one "
       "micro-step reads the whole batch, today's behaviour. It buys capacity, not speed: the same tokens are read.",
       {"min": 1, "max": 16_777_216}),
    _p("optim.muon", "optimiser", "Muon", "json", "Muon on the layers' matrices (lr, momentum, weight_decay, decoupled_wd, rms_match); AdamW on the rest.", None),
    _p("optim.z_loss", "optimiser", "z-loss", "float", "A small penalty on the log of the softmax's normaliser, for a steadier output.", {"min": 0, "max": 1}),
    _p("optim.loss_mask", "optimiser", "loss mask", "enum", "Mask loss to assistant/model-emitted turns only (`assistant`) or supervise all tokens (`none`).", ["none", "assistant"]),
    _p("optim.ema", "optimiser", "EMA weights", "json", "Exponential moving average of fp32 master weights saved to ema.safetensors: {decay, start_frac, every_steps}.", None),
    _p("optim.distill_topk", "teaching", "top-K logit distillation", "json", "Zero-materialization chunked top-K teacher KL + CE distillation: {path, alpha, temperature}.", None),
    _p("model.doc_mask", "mixer", "intra-document mask", "bool", "Block cross-document attention and reset RoPE positions at <eos> boundaries.", [False, True]),
    _p("model.mup", "shape", "muP scaling", "bool", "Maximal Update Parameterization width scaling for zero-shot LR transfer to 0.5B.", [False, True]),
    _p("model.mup_base_width", "shape", "muP base width", "int", "Reference proxy width for muP scaling (e.g. 64 or 256).", {"min": 16, "max": 2048}),
    _p("model.mtp", "depth", "multi-token prediction heads", "int", "Auxiliary MTP lookahead heads during training (0=off, 1-4; zero inference cost).", {"min": 0, "max": 4}),
    _p("optim.mtp_weight", "optimiser", "MTP loss weight", "float", "Weight on the Multi-Token Prediction auxiliary cross-entropy loss (default 0.3).", {"min": 0.0, "max": 2.0}),
    # ---- Ostrom 400M pinnacle execution switches (CUDA training throughput)
    _p("execution.kernels", "optimiser", "kernel policy", "enum", "CUDA kernel selection policy (auto fused/Triton or strict_eager).", ["auto", "strict_eager"]),
    _p("execution.dist_strategy", "optimiser", "distributed strategy", "enum", "Multi-GPU data-parallel gradient/optimizer strategy (auto, ddp, or zero1).", ["auto", "ddp", "zero1"]),
    _p("execution.grad_comm_dtype", "optimiser", "gradient comm dtype", "enum", "Collective gradient reduction precision (auto, bf16, or fp32).", ["auto", "bf16", "fp32"]),
    _p("execution.sync_every", "optimiser", "sync interval", "int", "Optimizer/EMA host-sync interval in steps.", {"min": 1, "max": 256}),
    _p("execution.ema_device", "optimiser", "EMA device", "enum", "Where EMA shadow weights reside (auto, cpu, or gpu).", ["auto", "cpu", "gpu"]),
    _p("execution.defer_generative_evals", "optimiser", "defer generative evals", "bool", "Skip expensive generative evals during training steps and run them post-hoc.", [False, True]),
    _p("execution.tensor_core_align", "optimiser", "tensor core alignment", "int", "Preferred tensor dimension alignment multiple for CUDA Tensor Cores.", {"min": 8, "max": 256}),
    _p("execution.compile_mode", "optimiser", "torch.compile mode", "enum", "PyTorch Inductor compilation mode on CUDA.", ["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"]),
    _p("execution.compile_step", "optimiser", "compile full step", "bool", "Compile the fused forward+loss+backward step wrapper on CUDA.", [False, True]),
    _p("execution.cuda_graphs", "optimiser", "CUDA graphs", "enum", "Static-shape micro-step CUDA graph capture and replay policy.", ["off", "auto", "step"]),
    _p("execution.fused_optimizer", "optimiser", "fused optimiser", "enum", "Fused single-pass AdamW + BF16 compute writeback backend.", ["auto", "triton", "foreach", "eager"]),
    _p("execution.muon_ortho", "optimiser", "Muon orthogonaliser", "enum", "Matrix orthogonalisation schedule for Muon (5-step NS5 or 4-step Polar Express).", ["ns5", "polar_express"]),
    _p("execution.fused_projections", "optimiser", "fused projections", "bool", "Fuse parallel SwiGLU/GQA/DeltaNet input projections into single GEMMs with zero state_dict change.", [False, True]),
    _p("execution.grad_buffer", "optimiser", "gradient buffer", "enum", "Single contiguous FP32 gradient accumulation buffer (flat) vs per-parameter dict.", ["auto", "flat", "dict"]),
    _p("execution.selective_ckpt", "optimiser", "selective checkpointing", "enum", "Activation checkpointing granularity (off, ffn_only FFN-only recompute, cheap_ops saving GEMM/attn/Triton outputs, or full).", ["off", "ffn_only", "cheap_ops", "full"]),
    _p("execution.grad_overlap", "optimiser", "gradient overlap", "enum", "Overlap bucketed gradient all-reduce with backward on multi-GPU runs (auto, on, or off).", ["auto", "on", "off"]),
    _p("execution.fp8_backend", "optimiser", "FP8 / NVFP4 backend", "enum", "Low-precision linear GEMM backend on Hopper/Blackwell CUDA GPUs.", ["auto", "torchao", "transformer_engine"]),
    _p("optim.mtp_token_frac", "optimiser", "MTP token fraction", "float", "Fraction of sequence tokens scored by the auxiliary MTP head during training.", {"min": 0.01, "max": 1.0}),
    # ---- the schedule
    _p("optim.warmup_steps", "schedule", "warm-up", "int", "Steps the rate climbs for.", {"min": 0, "max": 100000}, master="training.warmup"),
    _p("optim.schedule", "schedule", "schedule", "enum", "The rate's course: cosine, constant, warm-up-stable-decay (wsd), or gentle plateau-slope WSD (wsd-slope).", ["cosine", "constant", "wsd", "wsd-slope"], master="training.schedule"),
    _p("optim.min_lr_ratio", "schedule", "floor", "float", "The rate it settles at, as a share of the peak.", {"min": 0, "max": 1}, master="training.schedule"),
    _p("optim.cooldown", "schedule", "cool-down", "float", "wsd's last share of the voyage, spent bringing the rate down.", {"min": 0, "max": 1}),
    # ---- teaching
    _p("optim.scaffold.weight", "teaching", "scaffold weight", "float", "How hard the scaffold pulls.", None, master="scaffold.weight"),
    _p("optim.scaffold.hold", "teaching", "scaffold hold", "float", "The share of the voyage the pull is held at full weight.", None, master="scaffold.hold"),
    _p("optim.scaffold.fade", "teaching", "scaffold fade", "float", "The share by which the pull is faded out.", None, master="scaffold.fade"),
    _p("optim.scaffold.release", "teaching", "scaffold release", "float", "When the pins are released, if at all.", None, master="scaffold.release"),
    _p("optim.scaffold.floor", "teaching", "scaffold floor", "float", "A floor under the pull (the standard has none).", None),
    _p("optim.scaffold.heads", "teaching", "pins", "list", "The heads pinned to a card, by layer and head.", None, master="scaffold.pins"),
    _p("optim.scaffold.riddles", "teaching", "riddles", "json", "Composed riddles pinned to a layer's head.", None, master="scaffold.riddles"),
    _p("optim.scaffold.sample", "teaching", "scaffold sample", "json", "How the scaffold samples its windows.", None),
    _p("optim.scaffold.probes", "teaching", "scaffold probes", "list", "Probes read during the pull.", None),
    _p("optim.teacher", "teaching", "teacher", "json", "Logit distillation from a Thorp run: {run, alpha, temperature}.", None),
    _p("optim.align", "teaching", "alignment", "json", "Attention from an outside model on the student's pieces: pairs, adaptive matching or a circuit.", None),
    _p("optim.copy_weight", "teaching", "copy weight", "json", "A pull to copy a donor's weights: {alpha, kind}.", None),
    _p("optim.core", "teaching", "the core", "json", "The recurrent core's switches, read by thorp/models/recur.py: kind (hrm or trm), high_layers, high_width, low_layers, low_width, cycles, steps, reset, one_step_grad, deep_supervision.", None, sizes=("1m", "9m", "21m", "50m"), master="training.core"),
    _p("optim.cot", "teaching", "chain of thought", "json", "A supervised stage on worked traces ({stage: sft}), and optionally their compression into continuous thoughts ({stage: latent}): {stage, source, latent_tokens}.", None, sizes=("21m", "50m"), master="training.cot"),
    _p("seeded_from", "teaching", "grown from", "json", "Grow a finished run into this one.", None, master="ship.built"),
    _p("transplant", "teaching", "transplant", "json", "Hand over a head from another run.", None),
    _p("rl", "teaching", "RLVR / post-training", "json", "Chartered RLSpec (rft, grpo, simpo, rft_then_grpo) for verified post-training.", None),
    # ---- evaluation
    _p("eval.sets", "evaluation", "eval sets", "list", "Held-out lists the ship is read on.", None),
    _p("eval.every_steps", "evaluation", "eval every", "int", "Steps between full evaluations.", None),
    _p("eval.evaluators", "evaluation", "evaluators", "list", "The readings taken at every evaluation.", None, master="bar.curiosity"),
    _p("eval.light", "evaluation", "light evals", "json", "The quick readings between full ones: {every_steps, evaluators}.", None),
    _p("eval.options", "evaluation", "eval options", "json", "Settings for particular evaluators.", None),
    _p("eval.targets", "evaluation", "targets", "json", "The marks a ship is judged against.", None, master="bar.targets"),
    _p("eval.offline", "evaluation", "offline evals", "list", "Evaluators scored later from saved weights.", None),
    # ---- the aim (16 November: a charter's aim is a value, so it versions and is signed like the hull)
    # It lived on `fleet.charters`, one row a size and not versioned: the one statement about what a ship is *for* was the
    # only one nobody signed, and "Merlin's aims are not IFEval" could be edited without a signature. It renders nowhere.
    _p("charter.aim", "evaluation", "the aim", "text",
       "What this version is for, in Justin's words: the claim a ship of this size makes.", None, path=None),
    _p("charter.bar", "evaluation", "the bar", "text",
       "What it must beat, and how the reading is taken: the model, the test, and who scored it.", None, path=None),
    _p("charter.metric", "evaluation", "the metric", "text",
       "The one reading the aim is decided on.", None, path=None),
    _p("charter.better", "evaluation", "better is", "enum",
       "Which way the metric runs.", ["higher", "lower"], path=None),
    _p("checkpoint.every_steps", "evaluation", "checkpoint every", "int", "Steps between checkpoints.", None),
    _p("checkpoint.every_minutes", "evaluation", "checkpoint every N minutes", "int", "A checkpoint is also due when this many minutes have passed since the last: caps the work a preemption loses. Interruptible hires default to 12.", {"min": 1, "max": 600}),
    _p("checkpoint.keep_last", "evaluation", "keep last checkpoints", "int", "How many most-recent checkpoints retention keeps.", {"min": 1, "max": 1000}),
    _p("checkpoint.cloud_keep_last", "evaluation", "keep last in the bucket", "int", "How many most-recent committed checkpoints stay in the bucket (plateaus, phase boundaries and keep_every steps always stay). Unset: none is ever deleted from the bucket.", {"min": 1, "max": 1000}),
    _p("checkpoint.keep_every", "evaluation", "keep every N steps", "int", "Always retain checkpoints at multiples of this step count.", {"min": 1, "max": 10_000_000}),
    _p("checkpoint.save_plateau", "evaluation", "save WSD plateau", "bool", "Always save and pin the WSD plateau checkpoint before cooldown.", [False, True]),
    # ---- the standard: what the SOP held that is not a value a spec writes (retired into the charters, 14 November; Justin: "reitre the SOP").
    # Not written to a spec (no spec_path): the rules, the readings and the definitions a charter carries beside its values.
    _p("standard.from", "standard", "carried from", "text", "The SOP version these values were carried from, and when it was adopted.", None, path=""),
    _p("standard.cards", "standard", "the cards", "list", "The cards a ship is pinned to, in the standard's order.", None, path=""),
    _p("standard.pinning", "standard", "pinning depth", "json", "The layer each card sits at for this size.", None, path=""),
    _p("standard.phases", "standard", "the phases", "json", "The phase definitions: content, scaffold, the return leg.", None, path=""),
    _p("standard.control", "standard", "the control schedule", "json", "The dynamic pin and card schedule and its probe.", None, path=""),
    _p("standard.chart", "standard", "the star chart", "json", "The ten-point chart read on every voyage.", None, path=""),
    _p("standard.depth", "standard", "depth rule", "json", "How a size's layers follow its parameter budget.", None, path=""),
    _p("standard.readings", "standard", "the reading contract", "list", "The evaluators every voyage is read on.", None, path=""),
    _p("standard.embeddings", "standard", "embedding versions", "json", "The piece counts on offer and the control tokens each declares.", None, path=""),
    _p("standard.goals", "standard", "the standard's goals", "json", "The aims the standard was adopted for.", None, path=""),
    _p("standard.post", "standard", "the return leg's definition", "json", "What the standard says the return leg is.", None, path=""),
    _p("standard.rules", "standard", "content rules", "json", "The rules on content (clean, order, refusals, opt-in) the standard held for every size.", None, path=""),
    # ---- the run's bookkeeping (hashed: they are part of the run's id, so a charter carries them)
    _p("run.goal", "run", "goal", "int", "The expedition goal a voyage serves.", None, path="goal"),
    _p("run.departures", "run", "departures", "list", "The blocks of the standard the voyage departs from, and why.", None, path="departures"),
    _p("run.seed", "run", "seed", "int", "The random seed.", None, path="seed"),
    # ---- the return leg
    _p("post", "leg", "the return leg", "json", "What an instruct ship's return leg sails: seed, turns, stages, lr, thinking, tools, pull.", None, sizes=("9m", "21m", "50m"), master="leg.*"),
    _p("post.orchestrator", "leg", "orchestrator", "json", "How the return leg's harness divides a request: the ship alone (none), a worker under a bigger orchestrator (worker), or the orchestrator itself. {mode, planner, max_workers}.", None, sizes=("9m", "21m", "50m"), master="leg.orchestrator"),
]
for _p_ in PARAMS:
    if _p_["key"].startswith("standard."):
        _p_["spec_path"] = None  # carried beside the values, never written to a spec
for _i, _p_ in enumerate(PARAMS):
    _p_["ordinal"] = _i + 1
# a parameter the hull fixes and no spec writes: it has no place in a spec
for _p_ in PARAMS:
    if _p_["key"] == "model.biases":
        _p_["spec_path"] = None

BY_KEY = {p["key"]: p for p in PARAMS}

# where a master-charter row's words come from, parameter by parameter: row key -> parameters (launch.py PARAMS)
MASTER_ROWS: dict[str, list[str]] = {}
for _p_ in PARAMS:
    m = _p_["master_row"]
    if m:
        MASTER_ROWS.setdefault(m, []).append(_p_["key"])
MASTER_ROWS["ship.built"] = ["seeded_from"]
for _leg in ("leg.inherits", "leg.turns", "leg.stages", "leg.lr", "leg.thinking", "leg.tools", "leg.pull"):
    MASTER_ROWS[_leg] = ["post"]
MASTER_ROWS.pop("leg.*", None)
MASTER_ROWS["bar.curiosity"] = ["eval.evaluators"]
MASTER_ROWS["training.schedule"] = ["optim.schedule", "optim.min_lr_ratio"]
MASTER_ROWS["tokeniser.pieces"] = ["tokeniser.kind", "tokeniser.vocab"]


def _c(param, value, name, gloss, status="built", backends=("mlx", "torch"), subparams=None, cost=None, evidence=None, notes=""):
    return dict(param=param, value=value, name=name, gloss=gloss, status=status, backends=list(backends),
                subparams=subparams or {}, cost=cost or {}, evidence=evidence or [], notes=notes)


def _ev(cite, url="", what=""):
    return {"citation": cite, "url": url, "what": what}


_MLX = ("mlx",)
_BOTH = ("mlx", "torch")
_NONE: tuple = ()

COMPONENTS: list[dict] = [
    # ---- shape and mixer
    _c("model.family", "gpt", "GPT", "One stack of identical blocks.", backends=_BOTH),
    _c("model.layers", ON, "layers", "Any number the budget allows.", backends=_BOTH),
    _c("model.width", ON, "width", "Any width the heads divide.", backends=_BOTH),
    _c("model.heads", ON, "heads", "Any count that divides the width.", backends=_BOTH),
    _c("model.kv_heads", ON, "grouped-query attention", "Fewer key/value heads than query heads.", backends=_BOTH,
       evidence=[_ev("Ainslie et al. 2023, GQA", "", "key/value sharing at little cost")]),
    _c("model.context", ON, "context", "The window.", backends=_BOTH),
    _c("model.stretch", ON, "the stretch", "Train short, lengthen the window for the voyage's end.", backends=_BOTH),
    _c("model.backend", "torch", "CUDA (torch)", "The same models in PyTorch for a hired GPU. The hull switches added on 14 November are built in MLX only.", backends=_BOTH),
    _c("model.head_dim", ON, "head size", "A head's width decoupled from width over heads.", "built", _BOTH),
    _c("model.layout", ON, "per-layer layout", "One entry a layer: attn, ssm, deltanet, parallel, branch, ffn_only.", "built", _MLX),
    _c("model.mixer", "attention", "softmax attention", "Causal softmax attention, fused kernel.", backends=_BOTH),
    _c("model.mixer", "mamba2", "Mamba-2", "A state-space mixer: a gated recurrence with a chunked scan, in MLX ops.", "built", _MLX,
       subparams={"heads": "int?", "d_state": "int", "d_conv": "int?", "expand": "int?"},
       evidence=[_ev("Dao and Gu 2024, Transformers are SSMs", "https://arxiv.org/abs/2405.21060", "SSD: the state-space and attention duality")]),
    _c("model.mixer", "deltanet", "Gated DeltaNet", "Linear attention with a gated delta rule: a matrix state updated by a correction.", "built", _MLX,
       subparams={"heads": "int?", "head_dim": "int?"},
       evidence=[_ev("Yang et al. 2025, Gated Delta Networks", "https://arxiv.org/abs/2412.06464", "the mixer Qwen3.8 builds half its layers from")]),
    _c("model.window", ON, "sliding window", "Each piece reads only the last N.", "built", _MLX),
    _c("model.mamba", ON, "Mamba-2 settings", "The state-space mixer's own settings.", "built", _MLX),
    _c("model.deltanet", ON, "DeltaNet settings", "The linear-attention mixer's own settings.", "built", _MLX),
    _c("model.attn_gate", "softplus", "softplus attention gate",
       "A learned dimension-wise softplus gate on the attention output, before the output projection: log2(1 + 2^x), 1 at init.",
       "built", _BOTH,
       evidence=[_ev("K2-Horizon (IFM 2026)", "https://arxiv.org/abs/2611.21003",
                     "softplus attention gating strengthens reasoning; §2.3")]),
    # 3 December, step 7 of the CUDA plan: gpt_torch_ext.MLA and AttnX's sigmoid gate; the Mac refuses both by name
    _c("model.mixer", "mla", "multi-head latent attention",
       "Each piece is cached as one compressed note and one RoPE key shared by the heads, from which every head's keys "
       "and values are read back: kv_rank + rope_dim numbers a piece a layer, where attention keeps 2 x heads x head "
       "size.", "built", ("torch",),
       subparams={"kv_rank": "int?", "q_rank": "int?", "rope_dim": "int?"},
       evidence=[_ev("DeepSeek-AI 2024, DeepSeek-V2", "https://arxiv.org/abs/2405.04434",
                     "multi-head latent attention, eqs 9 to 19; DeepSeek-V3's inference/model.py read 3 Dec"),
                 _ev("AMD 2026, Instella-MoE-16B-A3B", "https://huggingface.co/amd/Instella-MoE-16B-A3B-Base",
                     "gated MLA with no query squeeze (q_lora_rank null)")]),
    _c("model.mla", ON, "latent attention settings", "The mla mixer's kv_rank, q_rank and rope_dim.", "built", ("torch",)),
    _c("model.attn_gate", "sigmoid", "sigmoid attention gate",
       "sigmoid(gate_proj(x)) times the heads' outputs, one gate a channel, read from the layer's normed input. Its "
       "weights start at zero, so every gate starts at one half: unlike softplus, the run does not start as the base.",
       "built", ("torch",),
       evidence=[_ev("AMD 2026, Instella-MoE-16B-A3B, modeling_instella_moe.py",
                     "https://huggingface.co/amd/Instella-MoE-16B-A3B-Base", "attn_output * sigmoid(gate_proj(hidden))"),
                 _ev("Moonshot AI 2026, Kimi K3", "https://github.com/MoonshotAI/Kimi-K3",
                     "24 gated MLA layers beside 69 KDA; the report's equation 7 was not read")]),
    # 3 December, step 8 of the CUDA plan: gpt_torch_ext.Indexer; the Mac refuses it by name
    _c("model.sparse_attn", ON, "sparse attention",
       "A scorer reading a detached copy of the layer's input picks the earlier pieces (or blocks) each query may read, "
       "applied as a mask on the attention scores; it learns only from the KL divergence of the attention's weights to "
       "its own. The mask is the reference and saves nothing in training: the saving is a kernel that reads only the "
       "chosen keys, not built. At 4k with top_k 2,048 it picks half of everything; it earns its place from about 16k.",
       "built", ("torch",),
       subparams={"top_k": "int", "kind": "token|block?", "index_heads": "int?", "index_dim": "int?", "block": "int?",
                  "kl_weight": "float?"},
       evidence=[_ev("DeepSeek-AI 2025, DeepSeek-V3.2", "https://arxiv.org/abs/2512.02556",
                     "the lightning indexer and top-k token selection, a dense warm-up then sparse training"),
                 _ev("Zhipu AI 2026, GLM-5", "https://arxiv.org/abs/2602.15763",
                     "the same selection; a non-deterministic top-k broke reinforcement learning"),
                 _ev("MiniMax 2026", "https://arxiv.org/abs/2606.13392",
                     "block selection a key/value group, the query's own block always")]),
    # 3 December, step 5 of the CUDA plan: gpt_torch_ext.AttnX.sinks; the Mac refuses it by name
    _c("model.attn_sink", "true", "learned attention sinks",
       "One learned logit a query head, an extra column in the attention scores that is never masked and is dropped "
       "after the softmax, so a head may attend to nothing; true starts it at 0, a number is its start.", "built", ("torch",),
       evidence=[_ev("gpt-oss (OpenAI 2025), gpt_oss/torch/model.py", "https://github.com/openai/gpt-oss",
                     "a learned sink a head, paired with sliding windows on alternate layers"),
                 _ev("Xiao et al. 2023, attention sinks", "https://arxiv.org/abs/2309.17453",
                     "heads park attention on a first token when nothing else fits; a learned sink gives them a place")]),
    # ---- feed-forward
    _c("model.feed_forward", "gelu", "GELU, 4x", "The plain feed-forward layer: GELU at four times the width.", backends=_BOTH),
    _c("model.feed_forward", "swiglu", "SwiGLU", "A gated feed-forward; its hidden width is cut to 8/3 to keep the parameters.", backends=_BOTH,
       evidence=[_ev("Shazeer 2020, GLU variants", "", "gated layers beat plain ones"), _ev("MobileLLM (Liu et al. 2024)", "", "+1.3 points at 125M; untested below 10M until the 300k juice experiments")]),
    _c("model.feed_forward", "relu2", "squared ReLU", "ReLU squared at 4x.", backends=_MLX, evidence=[_ev("So et al. 2021, Primer", "", "squared ReLU found by search")]),
    _c("model.feed_forward", "geglu", "GeGLU", "A GELU-gated feed-forward at 8/3.", "built", _MLX),
    # CUDA too (3 December): gpt_torch_ext.MoE is gpt_ext.MoE weight for weight, and the torch loop adds its balancing loss
    _c("model.feed_forward", "moe", "mixture of experts", "Many small feed-forwards; a router sends each piece to the top few.", "built", _BOTH,
       subparams={"experts": "int", "top_k": "int", "shared_experts": "int?", "aux_weight": "float?", "capacity": "float?",
                  "dispatch": "dense|grouped?", "scores": "softmax|sigmoid?", "balance": "loss|bias|quantile?", "bias_rate": "float?",
                  "quantile_bins": "int?", "latent": "int?", "latent_norm": "bool?", "expert": "gelu|swiglu|relu2?",
                  "expert_hidden": "int?"},
       evidence=[_ev("Fedus et al. 2021, Switch Transformers", "", "top-1 routing and the balancing loss"),
                 _ev("Wang et al. 2024, auxiliary-loss-free load balancing", "https://arxiv.org/abs/2408.15664",
                     "a per-expert routing bias, stepped by 0.001 toward an even load, balances without a loss term "
                     "(balance: bias; CUDA only)"),
                 _ev("Jianlin Su 2026, quantile balancing", "https://kexue.fm/archives/11619",
                     "the bias set in one step to minus each expert's margin quantile; Kimi K3 and Marin use it "
                     "(balance: quantile; CUDA only)"),
                 _ev("LatentMoE, NVIDIA 2026", "https://arxiv.org/abs/2601.18089",
                     "routed experts in a narrower latent space, more of them for the same compute; Nemotron 3 Super "
                     "(latent; CUDA only)")]),
    _c("model.feed_forward", "none", "no feed-forward", "A layer with attention only.", "built", _MLX),
    # torch too (26 November): gpt_torch_ext.ffn_hidden reads it, and train_torch honours it; marked MLX-only until then
    _c("model.ffn_ratio", ON, "feed-forward ratio", "The hidden width as a multiple of the width.", "built", _BOTH),
    _c("model.moe", ON, "mixture-of-experts settings",
       "experts, top_k, shared_experts, aux_weight, capacity, and dispatch: dense (every expert reads every piece) or grouped "
       "(on CUDA each expert reads only its own pieces; the Mac computes it dense, the same sums). CUDA only: scores "
       "(softmax across the experts, or sigmoid, each on its own) and balance (loss, or bias: a per-expert nudge, stepped "
       "by bias_rate after each step, that keeps the experts evenly used with no loss term; or quantile: the nudge set "
       "in one step from where each expert's cut-off falls, counted in quantile_bins bins so the cards can add them up). Also CUDA only: latent (the routed experts "
       "work at a narrower width behind one shared way down and up, so a layer can hold more of them), latent_norm, "
       "expert (gelu, swiglu or relu2) and expert_hidden (each expert's own hidden width).",
       "built", _BOTH),
    # ---- norm
    _c("model.norm", "layernorm", "LayerNorm", "Mean-centred and scaled, before each sublayer.", backends=_BOTH),
    _c("model.norm", "rmsnorm", "RMSNorm", "Scaled only, no centring.", backends=_BOTH, evidence=[_ev("Zhang and Sennrich 2019", "", "as good as LayerNorm, cheaper")]),
    _c("model.qk_norm", "true", "query/key norm", "An RMSNorm on each head's queries and keys.", backends=_BOTH, evidence=[_ev("Henry et al. 2020", "", "stable at a higher rate")]),
    _c("model.norm_place", "pre", "pre-norm", "The norm before each sublayer (the hull's).", backends=_BOTH),
    _c("model.norm_place", "post", "post-norm", "The norm after each sublayer's sum.", "built", _MLX),
    _c("model.norm_place", "sandwich", "sandwich norm", "A norm before and after each sublayer.", "built", _MLX),
    # ---- positions
    _c("model.positions", "learned", "learned positions", "An embedding a position, added to the piece's.", backends=_BOTH),
    _c("model.positions", "rope", "rotary positions", "Rotary positions on queries and keys, so attention sees distance.", backends=_BOTH, evidence=[_ev("Su et al. 2021, RoFormer", "", "relative position by rotation")]),
    _c("model.positions", "alibi", "ALiBi", "A linear bias on attention by distance.", "built", _MLX),
    _c("model.positions", "nope", "no positions", "Causal attention alone carries order.", "built", _BOTH),
    _c("model.positions", "path", "PaTH Householder positions", "Data-dependent accumulated Householder state transforms on full-attention lookouts (NeurIPS 2025).", "built", ("torch",)),
    _c("model.rope_base", ON, "rotary base", "The base of the rotary frequencies.", "built", _MLX),
    # ---- embeddings
    _c("model.embeddings", "tied", "tied table", "One table reads the pieces and writes them.", backends=_BOTH),
    _c("model.embeddings", "untied", "untied table", "A table to read and another to write.", "built", _MLX),
    _c("model.embed_dim", ON, "factorised embedding", "A smaller table projected up to the width (ALBERT).", "built", _MLX),
    _c("model.biases", "none", "no bias terms", "The hull has none.", backends=_BOTH),
    # ---- depth
    _c("model.loop", ON, "looped stack", "The stack run N times, the same weights each pass.", backends=_BOTH, evidence=[_ev("Saunshi et al. 2025", "", "looped models on reasoning")]),
    _c("model.value_residual", "true", "value residual", "Later layers mix in the first layer's values.", backends=_BOTH, evidence=[_ev("ResFormer (Zhou et al. 2024)", "", "")]),
    _c("model.unet_skips", "true", "U-Net skips", "Early layers' outputs added to late layers' inputs.", "built", _BOTH),
    # 3 December, step 6 of the CUDA plan: gpt_torch_ext.GPTExt._walk_res; the Mac refuses it by name
    _c("model.attn_res", ON, "block attention residuals",
       "Each sublayer reads a learned softmax mix of the embedding, each finished block's output and the current "
       "block's running sum; zero queries start as their plain average.", "built", ("torch",),
       evidence=[_ev("Moonshot AI 2026, Attention Residuals", "https://arxiv.org/abs/2603.15031",
                     "block attention residuals; Kimi K3 uses blocks of 12 of 93 layers")]),
    _c("model.mhc", ON, "manifold-constrained hyper-connections",
       "DeepSeek mHC: 4-stream parallel residual highway mixed through Birkhoff doubly-stochastic Sinkhorn-Knopp "
       "projections (spectral norm <= 1), curbing late-layer rank collapse and residual amplification.", "built", ("torch",),
       evidence=[_ev("DeepSeek-AI 2025, mHC", "https://arxiv.org/abs/2512.24880",
                     "Manifold-Constrained Hyper-Connections via log-domain Sinkhorn-Knopp")]),
    _c("model.share", ON, "layer sharing", "Block-wise weight sharing between layers.", "built", _BOTH, evidence=[_ev("MobileLLM-LS (Liu et al. 2024)", "", "")]),
    _c("model.mtp", ON, "multi-token prediction", "Lightweight auxiliary lookahead heads (t+2..t+k) sharing output embeddings; discarded at inference.", "built", ("torch",),
       evidence=[_ev("DeepSeek-V3 2024", "", "MTP strengthens structured planning at zero inference cost")]),
    _c("optim.mtp_weight", ON, "MTP loss weight", "Scale factor on Multi-Token Prediction auxiliary CE loss.", "built", ("torch",)),
    # ---- the core the blocks are built on (15 November)
    _c("model.core", "feedforward", "feed-forward core", "Today's stack: attention and feed-forward in one pass; the hull's own.", backends=_BOTH),
    _c("model.core", "hierarchical-recurrent", "hierarchical recurrent core",
       "Two coupled recurrent modules — one slow and abstract, one fast and detailed — run in one forward pass under deep supervision, with no chain-of-thought data and no pretraining.",
       "planned", _NONE, subparams={"high_steps": "int?", "low_steps": "int?"},
       evidence=[_ev("Wang et al. 2026, Hierarchical Reasoning Model", "https://arxiv.org/abs/2506.21734",
                     "27M params on 1,000 samples: near-perfect Sudoku and mazes, above much larger models on ARC")]),
    _c("model.core", "energy-recurrent", "energy-based reasoner",
       "One latent state refined by gradient descent on a learned energy: the gradient refines it, its norm says when to stop, and the energy value ranks rival samples — one function where a looped reasoner needs a halting head and a verifier.",
       "built", _MLX,
       evidence=[_ev("Chen et al. 2026, Energy-Based Reasoners", "https://arxiv.org/abs/2611.08977",
                     "99.9% on Sudoku-Extreme at 1.8M parameters, 345x less inference compute than the next-best model, "
                     "without an external verifier")]),
    _c("model.energy", ON, "the energy reasoner's switches",
       "Segments, steps, the truncated-gradient window, the step size, the noise, the stopping threshold, the lattice's cells, the second-order switch and deep supervision.",
       "built", _MLX,
       subparams={"segments": "int?", "steps": "int?", "grad_window": "int?", "alpha": "float?", "sigma": "float?",
                  "tau": "float?", "cells": "int?", "second_order": "bool?", "deep_supervision": "bool?",
                  "project": "bool?"},
       evidence=[_ev("Chen et al. 2026, Energy-Based Reasoners", "https://arxiv.org/abs/2611.08977",
                     "the update is -alpha * grad_z E, so training needs second-order gradients (appendix A.3); "
                     "`second_order: false` is the approximation, not the method")]),
    # ---- tokeniser and reading
    *[_c(p, ON, BY_KEY[p]["label"], BY_KEY[p]["gloss"], backends=_BOTH) for p in (
        "tokeniser.kind", "tokeniser.vocab", "tokeniser.byte_fallback", "tokeniser.train_on", "tokeniser.symbols",
        "phases", "data.recipe", "data.passes", "data.order", "data.clean", "data.megashards", "data.megashards_prefix", "data.licence", "data.refuse", "data.stages", "data.opt_in", "data.turns",
        "data.first", "data.first_repeats", "optim.name", "optim.lr", "optim.betas", "optim.weight_decay", "optim.grad_clip",
        "optim.precision", "optim.batch_tokens", "optim.micro_batch", "optim.warmup_steps", "optim.min_lr_ratio", "eval.sets", "eval.every_steps",
        "eval.evaluators", "eval.light", "eval.options", "eval.targets", "eval.offline",
        "checkpoint.every_steps", "checkpoint.every_minutes", "checkpoint.keep_last", "checkpoint.cloud_keep_last", "checkpoint.keep_every", "checkpoint.save_plateau",
        "run.goal", "run.departures", "run.seed")],
    _c("data.search", ON, "the search mix",
       "Generated, verifiable search tasks — ARC, Sudoku, mazes — with their answers. Tasks, not text, so the period corpus ceiling does not apply.",
       "planned", _NONE, subparams={"arc": "float?", "sudoku": "float?", "maze": "float?"},
       evidence=[_ev("ARC (Chollet 2019)", "https://arxiv.org/abs/1911.01547", "the abstraction-and-reasoning corpus the 300k is already read on")]),
    # ---- optimiser and schedule
    _c("optim.fp8", "true", "FP8 matmuls", "torchao's FP8 training for the layers' linears (the `fp8` dependency group).",
       "built", ("torch",), evidence=[_ev("torchao float8 training", "", "about 1.3-1.5x on Hopper at 1B+, near-equal loss")]),
    _c("optim.schedule", "cosine", "cosine", "A cosine course down to the floor.", backends=_BOTH),
    _c("optim.schedule", "constant", "constant", "The peak rate throughout.", backends=_BOTH),
    # torch too (25 November): train_torch reads train.lr_at, the one schedule, and keeps the plateau checkpoint
    _c("optim.schedule", "wsd", "warm-up, stable, decay", "The peak rate until the last share, then a short decay.", backends=_BOTH, evidence=[_ev("Hu et al. 2024, MiniCPM", "", "")]),
    _c("optim.schedule", "wsd-slope", "WSD with gentle plateau slope", "Warm-up, gentle 1.0 -> 0.5 plateau glide to prevent late-plateau Muon stalls, then 1 - sqrt cooldown.", backends=_BOTH),
    _c("optim.cooldown", ON, "cool-down", "wsd's last share.", backends=_BOTH),
    _c("optim.muon", ON, "Muon", "Muon on the layers' matrices; AdamW on the rest.", backends=_BOTH, evidence=[_ev("Jordan et al. 2024", "", "modded-nanogpt")]),
    _c("optim.z_loss", ON, "z-loss", "A penalty on the log of the softmax's normaliser.", "built", _BOTH),
    _c("data.mix", "true", "batch-mixed stages", "Stages interleaved batch-by-batch across the voyage.", "built", _BOTH),
    _c("data.mix", "rows", "row-mixed stages", "Stages interleaved window-by-window within every batch.", "built", _BOTH),
    _c("optim.loss_mask", "assistant", "assistant-only loss mask", "Supervise only model-emitted <think>/<tool_call>/<answer>/<rate>/<end> spans inside marked turns.", "built", ("torch",)),
    _c("optim.ema", ON, "EMA shadow weights", "Maintain fp32 EMA weights during decay and save ema.safetensors beside checkpoints.", "built", ("torch",),
       subparams={"decay": "float?", "start_frac": "float?", "every_steps": "int?"}),
    _c("optim.distill_topk", ON, "top-K logit distillation", "Zero-materialization chunked forward KL over precomputed top-K teacher logits.", "built", ("torch",),
       subparams={"path": "str", "alpha": "float?", "temperature": "float?"}),
    _c("model.doc_mask", "true", "intra-document masking", "Prevent cross-document attention leakage and reset RoPE at <eos>.", "built", ("torch",)),
    _c("model.mup", "true", "muP scaling", "Width-invariant initialization and per-parameter LR scaling.", "built", ("torch",)),
    _c("model.mup_base_width", ON, "muP base width", "Reference width for muP scaling.", "built", ("torch",)),
    # ---- teaching
    *[_c(p, ON, BY_KEY[p]["label"], BY_KEY[p]["gloss"], backends=_BOTH) for p in (
        "optim.scaffold.weight", "optim.scaffold.hold", "optim.scaffold.fade", "optim.scaffold.release", "optim.scaffold.floor",
        "optim.scaffold.heads", "optim.scaffold.riddles", "optim.scaffold.sample", "optim.scaffold.probes", "optim.teacher",
        "optim.copy_weight", "seeded_from", "transplant", "rl")],
    _c("optim.align", ON, "teacher alignment", "A pull toward an outside model's attention, mapped onto the student's pieces.", backends=_MLX,
       evidence=[_ev("Falcon-H1-Tiny-90M", "", "the teacher read for the 300k's alignment arms")]),
    _c("optim.core", ON, "the recurrent core's switches",
       "Kind, the two modules' layers and widths, cycles, steps, reset, one-step gradient and deep supervision.",
       "planned", _NONE,
       subparams={"kind": "str", "high_layers": "int?", "high_width": "int?", "low_layers": "int?", "low_width": "int?",
                  "cycles": "int?", "steps": "int?", "reset": "bool?", "one_step_grad": "bool?",
                  "deep_supervision": "bool?"},
       evidence=[_ev("Wang et al. 2026, Hierarchical Reasoning Model", "https://arxiv.org/abs/2506.21734",
                     "deep supervision and one-step gradient are switches, not assumptions; the ablation credits "
                     "deep supervision with most of the result")]),
    _c("optim.cot", ON, "chain of thought",
       "A supervised stage on worked traces, then optionally their compression into continuous thoughts.",
       "planned", _NONE, subparams={"stage": "str", "source": "str?", "latent_tokens": "int?"},
       evidence=[_ev("Hao et al. 2025, Coconut", "https://arxiv.org/abs/2412.06769",
                     "reasoning in a continuous latent space: one thought encoding several next steps")]),
    *[_c(p, ON, BY_KEY[p]["label"], BY_KEY[p]["gloss"], backends=_BOTH) for p in BY_KEY if p.startswith("standard.")],
    _c("post", ON, "the return leg", "Seed, turns, stages, rate, thinking, tools and pull.", backends=_BOTH),
    _c("post.orchestrator", ON, "the orchestrator",
       "How the harness divides a request: the ship alone, a worker under a bigger orchestrator, or the orchestrator itself. A harness row, not a training one.",
       "planned", _NONE, subparams={"mode": "str", "planner": "str?", "max_workers": "int?"},
       evidence=[_ev("Anthropic, multi-agent research system", "https://www.anthropic.com/research/multi-agent-research-system",
                     "orchestrator-worker: 15x chat tokens; wins on breadth-first work, not on coupled work")]),
]
# the pins and riddles the scaffold names are built for MLX and torch alike (the torch loop honours them, train_torch.py)

# what the old hull builds when a spec leaves a key out: a null value in a charter version means one of these
HULL_DEFAULTS: dict[str, Any] = {
    "model.kv_heads": 0, "model.mixer": "attention", "model.feed_forward": "gelu", "model.norm": "layernorm",
    "model.qk_norm": False, "model.norm_place": "pre", "model.positions": "learned", "model.embeddings": "tied",
    "model.biases": "none", "model.loop": 1, "model.value_residual": False, "model.unet_skips": False,
    "optim.name": "adamw", "optim.schedule": "cosine", "optim.cooldown": None,
    "model.core": "feedforward",
}

# What a part costs at the 300k shape (6 layers of 48, two heads), against the old hull on MLX: parameters (exact) and the time of
# a training step (a ratio; thorp scripts/measure_components.py, 14 November 2026, batch 8 x 256). Step times are noisy while a
# voyage shares the GPU; a ratio near 1.0 means "no cost worth measuring".
_COST_NOTE = "300k shape 6x48, MLX, batch 8x256, scripts/measure_components.py, 14 Nov 2026; step ratios noisy beside a voyage"
COST: dict[tuple[str, str], dict] = {
    ("model.head_dim", ON): {"params": "-7% at head size 16 (of 24)", "step": "about the same"},
    ("model.ffn_ratio", ON): {"params": "-21% at 2x (the hull's is 4x)", "step": "about the same"},
    ("model.feed_forward", "geglu"): {"params": "the same as SwiGLU (8/3)", "step": "about 1.05x"},
    ("model.feed_forward", "none"): {"params": "-42% (no feed-forward at all)", "step": "about 0.55x"},
    ("model.feed_forward", "moe"): {"params": "+42% at 4 experts, top 2 (dense dispatch)", "step": "1.7 to 1.9x: every expert reads every piece"},
    ("model.norm_place", "post"): {"params": "none", "step": "about the same"},
    ("model.norm_place", "sandwich"): {"params": "+0.2% (a second norm a sublayer)", "step": "about 1.1x"},
    ("model.positions", "alibi"): {"params": "none", "step": "about the same (an explicit mask in place of the fused causal one)"},
    ("model.positions", "nope"): {"params": "none", "step": "about the same"},
    ("model.embeddings", "untied"): {"params": "+37% at the 300k (a second table of vocab x width)", "step": "about the same"},
    ("model.embed_dim", ON): {"params": "-24% at 16 (the table projected up)", "step": "about 1.1x"},
    ("model.unet_skips", "true"): {"params": "+3 (a weight a skip)", "step": "about the same"},
    ("model.share", ON): {"params": "-31% at every 2", "step": "about the same: the same depth is run"},
    ("model.window", ON): {"params": "none", "step": "about 1.05x (an explicit mask)"},
    ("model.mixer", "mamba2"): {"params": "+16% (expand 2, d_state 16)", "step": "1.7 to 1.8x"},
    ("model.mixer", "deltanet"): {"params": "+7%", "step": "2.7 to 2.8x (the delta rule's chunked solve)"},
    ("model.layout", ON): {"params": "+8% for attention and Mamba-2 alternating", "step": "about 1.4x"},
}
for _c_ in COMPONENTS:
    if (_c_["param"], _c_["value"]) in COST:
        _c_["cost"] = {**COST[(_c_["param"], _c_["value"])], "measured": _COST_NOTE}

# components a value of `False`/`0`/default needs none of: a spec that leaves the old hull on is never refused
OFF = {"model.loop": 1, "model.qk_norm": False, "model.value_residual": False, "model.unet_skips": False}


def rows() -> tuple[list[dict], list[dict]]:
    return PARAMS, COMPONENTS


def seed(conn=None, *, update: bool = False) -> dict:
    """Write the catalogue's rows to `fleet.params` and `fleet.setting_options`. Without `update`, only when the tables are empty
    (the rows are the catalogue once they are there); with it, each row is replaced by the seed's."""
    from sqlalchemy import text

    from nothingup.viable import store

    def go(s) -> dict:
        n = s.execute(text("select count(*) from fleet.params")).scalar() or 0
        if n and not update:
            return {"params": 0, "components": 0, "skipped": True}
        if n:
            # The ordinals are unique, so a renumbering must not collide. This was `ordinal + 1000000` until 16 November:
            # that collides once two rows stand 1,000,000 apart and overflows the int after enough re-seeds (a test
            # database had reached 2,048,202,752). Negating is its own inverse and cannot collide, so the canonical
            # ordinals below are always free; rows the seed does not carry (`run.sop`, retired from PARAMS) go back into a
            # fixed band by their own key afterwards, which is the same value on every run and never grows.
            s.execute(text("update fleet.params set ordinal = -ordinal where ordinal <> 0"))
        for p in PARAMS:
            s.execute(
                text(
                    "insert into fleet.params (key, grp, label, gloss, kind, allowed, spec_path, sizes, master_row, ordinal) "
                    "values (:key, :grp, :label, :gloss, :kind, cast(:allowed as jsonb), :spec_path, :sizes, :master_row, :ordinal) "
                    "on conflict (key) do update set grp=excluded.grp, label=excluded.label, gloss=excluded.gloss, kind=excluded.kind, "
                    "allowed=excluded.allowed, spec_path=excluded.spec_path, sizes=excluded.sizes, master_row=excluded.master_row, "
                    "ordinal=excluded.ordinal"
                ),
                {**p, "allowed": json.dumps(p["allowed"])},
            )
        if n:
            s.execute(
                text(
                    "with o as (select key, row_number() over (order by key) as rn from fleet.params where ordinal < 0) "
                    "update fleet.params p set ordinal = 500000 + o.rn from o where p.key = o.key"
                )
            )
        for c in COMPONENTS:
            s.execute(
                text(
                    "insert into fleet.setting_options (param, value, name, gloss, status, backends, subparams, cost, evidence, notes) "
                    "values (:param, :value, :name, :gloss, :status, :backends, cast(:subparams as jsonb), cast(:cost as jsonb), "
                    "cast(:evidence as jsonb), :notes) "
                    "on conflict (param, value) do update set name=excluded.name, gloss=excluded.gloss, status=excluded.status, "
                    "backends=excluded.backends, subparams=excluded.subparams, cost=excluded.cost, evidence=excluded.evidence, "
                    "notes=excluded.notes"
                ),
                {**c, "subparams": json.dumps(c["subparams"]), "cost": json.dumps(c["cost"]), "evidence": json.dumps(c["evidence"])},
            )
        return {"params": len(PARAMS), "components": len(COMPONENTS), "skipped": False}

    if conn is not None:
        return go(conn)
    with store.session() as s:
        return go(s)


def main() -> None:
    import sys

    if "--seed" in sys.argv:
        print(seed(update="--update" in sys.argv))
        return
    for g, name in GROUPS:
        print(name)
        for p in (x for x in PARAMS if x["grp"] == g):
            comps = [c for c in COMPONENTS if c["param"] == p["key"]]
            bits = ", ".join(f"{c['value']}[{c['status']}{'/' + '+'.join(c['backends']) if c['backends'] else ''}]" for c in comps)
            print(f"  {p['key']:30} {bits}")


if __name__ == "__main__":
    main()
