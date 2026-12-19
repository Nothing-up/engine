"""Bring the 100m bake-off report up to date: arms 4 and 5, and three corrections.

Adds a `followup` block to the stored report (the recipe changes, interim scores at step 5,000 and corrections), and
fixes the verdict and protocol, which credited arms 1-3 with a final cooldown they never ran.

Revision ID: a1c4e7f0b2d5
Revises: 9f8e7d6c5b4a
"""

import json

from alembic import op
from sqlalchemy import text

revision = "a1c4e7f0b2d5"
down_revision = "9f8e7d6c5b4a"
branch_labels = None
depends_on = None

SCREEN_ID = "screen-20261215-mcp100m"

NEW = {'followup': {'status': 'Arms 4 and 5 are still training',
              'updated': '19 December 2026',
              'headline': 'Since the bake-off: Arms 4 and 5',
              'summary': "The bake-off chose Arm 1's design. Two follow-up arms keep that design, data, seed and "
                         'batch order, and test the training recipe instead: Arm 4 uses Muon, and Arm 5 is its '
                         'AdamW twin.',
              'points': ['Both follow-up arms are ahead of Arm 1 on training loss and on unseen prose and code at '
                         'step 5,000. Both leads are shrinking as training goes on.',
                         "Muon's lead over AdamW is small: 0.020 in training loss around step 5,000, and 0.011 "
                         'around step 8,000. The long-text tests disagree, so there is no winner yet.',
                         "Several recipe changes were made together, so we can't say which one helped. The "
                         'learning-rate warm-up and document separation are the main suspects, and neither has '
                         'been tested on its own.',
                         'This is one seed per arm, and the tool-calling tests are small. Treat narrow gaps as '
                         'ties.'],
              'tables': [{'title': 'What changed in the recipe',
                          'columns': ['Setting', 'Arms 1–3', 'Arm 4', 'Arm 5'],
                          'rows': [{'label': 'Optimiser',
                                    'format': 'text',
                                    'values': ['AdamW', 'Muon + AdamW', 'AdamW']},
                                   {'label': 'Learning-rate warm-up',
                                    'format': 'text',
                                    'values': ['None', '300 steps', '300 steps']},
                                   {'label': 'Z-loss', 'format': 'text', 'values': ['Off', '0.0001', '0.0001']},
                                   {'label': 'Document separation',
                                    'note': 'Stops the model carrying memory from one document into the next',
                                    'format': 'text',
                                    'values': ['Off', 'On', 'On']},
                                   {'label': '8-bit training maths',
                                    'note': 'Arms 1–3 almost certainly used it, but kept no direct record. Speeds '
                                            'up training; the weights themselves stay in higher precision',
                                    'format': 'text',
                                    'values': ['Auto', 'Off', 'Off']},
                                   {'label': 'Weight averaging (EMA)',
                                    'format': 'text',
                                    'values': ['Off', 'From step 11,642', 'From step 11,642']},
                                   {'label': 'Final cooldown',
                                    'format': 'text',
                                    'values': ['None', '2.00B → 2.18B tokens', '2.00B → 2.18B tokens']}]},
                         {'title': 'Interim scores after the same 655M tokens (step 5,000)',
                          'note': 'All five arms sat the same exams with the same code. These are early scores, '
                                  'not the final result.',
                          'columns': ['Test', 'Arm 1', 'Arm 2', 'Arm 3', 'Arm 4 · Muon', 'Arm 5 · AdamW'],
                          'rows': [{'label': 'Training loss, steps 4,500–4,999',
                                    'format': 'loss',
                                    'dir': 'low',
                                    'values': [2.6903, 2.6762, 2.6297, 2.623, 2.6432]},
                                   {'label': 'Training loss, steps 8,000–8,499',
                                    'format': 'loss',
                                    'dir': 'low',
                                    'values': [2.5686, 2.5576, 2.5317, 2.5259, 2.5372]},
                                   {'label': 'Unseen prose (bits per byte)',
                                    'format': 'bpb',
                                    'dir': 'low',
                                    'values': [1.33452, 1.3246, 1.30331, 1.30734, 1.30868]},
                                   {'label': 'Unseen code (bits per byte)',
                                    'format': 'bpb',
                                    'dir': 'low',
                                    'values': [1.07094, 1.06586, 1.03313, 1.02879, 1.04239]},
                                   {'label': 'Exact UUID recall at 4,096 tokens',
                                    'note': 'Arm 5 missed only the first piece of each UUID; the test shows it the '
                                            'correct earlier pieces as it goes',
                                    'format': 'text',
                                    'values': ['0/6', '4/6', '0/6', '6/6', '0/6']},
                                   {'label': 'Buried details found at 8,192 tokens',
                                    'format': 'pct',
                                    'dir': 'high',
                                    'values': [0.4375, 0.2188, 0.0469, 0.4375, 0.625]},
                                   {'label': 'When2Call',
                                    'note': 'n=400 · gaps between Arms 1, 4 and 5 are within noise',
                                    'format': 'pct',
                                    'values': [0.47, 0.46, 0.455, 0.4675, 0.46]},
                                   {'label': 'ARC-Easy',
                                    'note': 'n=200 · gaps are small',
                                    'format': 'pct',
                                    'values': [0.345, 0.35, 0.365, 0.37, 0.375]},
                                   {'label': 'BLiMP grammar',
                                    'format': 'pct',
                                    'dir': 'high',
                                    'values': [0.7543, 0.7248, 0.7254, 0.7415, 0.7469]}]}],
              'corrections': ['Arms 1–3 trained on AdamW, not Muon. Their settings asked for Muon but left out its '
                              'options, and the trainer silently fell back. It now refuses to start instead.',
                              'Arms 1–3 had no final cooldown. This page used to say the last 20% was a linear '
                              'cooldown, but the recorded learning rate only eased from 0.00080 to 0.00068 across '
                              'the whole run. The 5B–20B projections were built on that, so they are now marked '
                              'rough and no longer count towards the verdict.',
                              'The When2Call and ARC-Easy leads first credited to Arm 1 are within noise. Arm 1 is '
                              'still the pick, because of its long-context recall.'],
              'runs': [{'short': 'Arm 4 · Muon', 'run_id': 'fb68184caf729520b01b48e1f49ddcc2fa906c28'},
                       {'short': 'Arm 5 · AdamW', 'run_id': 'c94ada0bf0c7da8d0451c163a86a7c209cdd9689'}]},
 'verdict': {'status': 'complete',
             'reasons': ['Unbroken 4k–8k zero-shot extrapolation: 62.5% exact NIAH recall across every depth out '
                         "to 6,000 tokens (8k gain 2.89 vs Arm 2's 32.8% / 2.79 and Pure GQA's 0.0% / 0.70).",
                         'Only hull to hold 100% (6/6) exact multi-turn MCP UUID recall at 4,096 tokens (NLL 0.119 '
                         "vs Arm 2's 0.943 / 0% and Pure GQA's 4.719 / 0%).",
                         'Level on early tool-calling and reasoning: When2Call (50.25%) and ARC-Easy (37.0%) are '
                         'within noise of the other arms. The MCP JSON grammar lead (60% valid) comes from only 10 '
                         'prompts.',
                         'Best edge physics: smallest 8k KV+state footprint (42.7 MB, 4.7× smaller than Pure GQA) '
                         'and the smallest INT4-g64 quantization loss (+1.19 PPL, against +1.63 and +1.47).'],
             'summary': 'Arm 1 (20 GDN + 5 NoPE GQA layers) is selected as the flagship Nothing Up 100M MCP hull. '
                        'Trained strictly at 2,048 context, it was the only architecture to hold its NIAH recall '
                        'at 8k (62.5% flat at 2k, 4k, and 8k) and 100% exact multi-turn MCP deployment-UUID recall '
                        'at 4,096 tokens. It also had the smallest 8k cache (42.7 MB) and the smallest INT4 '
                        'quantization loss.',
             'headline': 'Winner: Arm 1 — 4:1 Gated DeltaNet + NoPE (25L, Option C)',
             'winner_key': 'arm1'},
 'protocol': {'seed': 42,
              'schedule': 'Slow linear slope, learning rate 0.00080 to 0.00068; no warm-up and no cooldown',
              'gpu_class': '1× NVIDIA RTX 5090 per arm (Vast.ai)',
              'tokeniser': 'nothingup-32k-mcp-v1 (32,768 vocab · native <tools>, <tool_call>, <tool_response>, '
                           '<think>)',
              'batch_tokens': 131072,
              'dataset_pack': 'mcp-100m-preflight-v1 (identical byte stream across all 3 arms)',
              'total_tokens': 6000082944,
              'eval_hardware': 'Apple Silicon MPS (PyTorch 2.15, deterministic greedy + teacher-forced log-probs)',
              'steps_per_arm': 15259,
              'tokeniser_sha': '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735',
              'total_gpu_usd': 8.47,
              'context_length': 2048,
              'tokens_per_arm': 2000027648}}

OLD = {'verdict': {'status': 'complete',
             'reasons': ['Unbroken 4k–8k zero-shot extrapolation: 62.5% exact NIAH recall across every depth out '
                         "to 6,000 tokens (8k gain 2.89 vs Arm 2's 32.8% / 2.79 and Pure GQA's 0.0% / 0.70).",
                         'Only hull to hold 100% (6/6) exact multi-turn MCP UUID recall at 4,096 tokens (NLL 0.119 '
                         "vs Arm 2's 0.943 / 0% and Pure GQA's 4.719 / 0%).",
                         'Strongest pre-SFT agentic aptitude: #1 on When2Call (50.25% acc_norm, 34.08% macro-F1), '
                         '#1 on ARC-Easy (37.0%), and #1 on zero-shot MCP JSON grammar (60% valid, 40% exact tool '
                         '+ schema keys).',
                         'Best long-horizon scaling & edge physics: steepest WSD cooldown drop (−0.0449), #1 '
                         'projected 20B loss (2.265), smallest 8k KV+state footprint (42.7 MB, 4.7× smaller than '
                         'Pure GQA), and tightest INT4-g64 quantization delta (+1.19 PPL).'],
             'summary': 'Arm 1 (20 GDN + 5 NoPE GQA layers) is selected as the flagship Nothing Up 100M MCP hull. '
                        'Trained strictly at 2,048 context, it was the only architecture to achieve zero '
                        'degradation in 8k zero-shot NIAH recall (62.5% flat at 2k, 4k, and 8k) and 100% exact '
                        'multi-turn MCP deployment-UUID recall at 4,096 tokens, while winning When2Call, ARC-Easy, '
                        'pre-SFT MCP JSON/schema accuracy, unseen English/Australian perplexity, INT4 quantization '
                        'resilience, 8k cache RAM (42.7 MB), and Chinchilla 20B scaling projection.',
             'headline': 'Winner: Arm 1 — 4:1 Gated DeltaNet + NoPE (25L, Option C)',
             'winner_key': 'arm1'},
 'protocol': {'seed': 42,
              'schedule': 'WSD (80% steady LR → 20% linear cooldown from step 12,207)',
              'gpu_class': '1× NVIDIA RTX 5090 per arm (Vast.ai)',
              'tokeniser': 'nothingup-32k-mcp-v1 (32,768 vocab · native <tools>, <tool_call>, <tool_response>, '
                           '<think>)',
              'batch_tokens': 131072,
              'dataset_pack': 'mcp-100m-preflight-v1 (identical byte stream across all 3 arms)',
              'total_tokens': 6000082944,
              'eval_hardware': 'Apple Silicon MPS (PyTorch 2.15, deterministic greedy + teacher-forced log-probs)',
              'steps_per_arm': 15259,
              'tokeniser_sha': '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735',
              'total_gpu_usd': 8.47,
              'context_length': 2048,
              'tokens_per_arm': 2000027648}}


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(
        text("update fleet.charter_screens set payload = payload || cast(:p as jsonb) where screen_id = :sid"),
        {"sid": SCREEN_ID, "p": json.dumps(NEW)},
    )


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(
        text(
            "update fleet.charter_screens set payload = (payload - 'followup') || cast(:p as jsonb) "
            "where screen_id = :sid"
        ),
        {"sid": SCREEN_ID, "p": json.dumps(OLD)},
    )
