"""Link charter stages to library-owned corpus builds.

Revision ID: 9f8e7d6c5b4a
Revises: f3a4b5c6d7e8
"""

from alembic import op
from sqlalchemy import text

revision = "9f8e7d6c5b4a"
down_revision = "f3a4b5c6d7e8"
branch_labels = None
depends_on = None

BUILDS = [('mcp-100m-stage1-75b-2k-v1', '100M MCP flagship — stage 1 foundation (75B, 2k)', 'pretrain', 'az://thorp-shards/megashards/mcp-100m-stage1-75b-2k-v1', 'megashards/mcp-100m-stage1-75b-2k-v1', '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735', 75000000000, None), ('mcp-100m-stage2-17b-4k-v1', '100M MCP flagship — stage 2 midtrain (17B, 4k)', 'pretrain', 'az://thorp-shards/megashards/mcp-100m-stage2-17b-4k-v1', 'megashards/mcp-100m-stage2-17b-4k-v1', '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735', 17000000000, None), ('mcp-100m-stage3-8b-8k-v1', '100M MCP flagship — stage 3 anneal (8B, 8k)', 'pretrain', 'az://thorp-shards/megashards/mcp-100m-stage3-8b-8k-v1', 'megashards/mcp-100m-stage3-8b-8k-v1', '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735', 8000000000, None), ('mcp-100m-stage4a-sft-300m', '100M MCP flagship — stage 4a SFT (300m tokens)', 'sft', 'az://thorp-shards/sources/mcp-100m-v2/stage4_sft_300m.jsonl', '', '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735', 299759704, 344613), ('mcp-100m-stage4a5-dpo-15k', '100M MCP flagship — stage 4a.5 SimPO (15k pairs)', 'simpo', 'az://thorp-shards/sources/mcp-100m-v2/stage4_dpo_15k.jsonl', '', '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735', None, 15000), ('mcp-100m-stage4b-rlvr-10k', '100M MCP flagship — stage 4b RLVR (10k prompts)', 'rlvr', 'az://thorp-shards/sources/mcp-100m-v2/rlvr_100m_pack_10k.jsonl', '', '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735', None, 10000)]
SOURCES = [('mcp-100m-stage1-75b-2k-v1', 'code_json_dev_qa', 'Code, JSON and developer Q&A', 0.35, 'skills'), ('mcp-100m-stage1-75b-2k-v1', 'curated_english_qa_au', 'Curated English Q&A (Australia)', 0.3, 'english'), ('mcp-100m-stage1-75b-2k-v1', 'math_crisp_reasoning', 'Maths and crisp reasoning', 0.2, 'skills'), ('mcp-100m-stage1-75b-2k-v1', 'long_context_retrieval', 'Long-context retrieval', 0.1, 'knowledge'), ('mcp-100m-stage1-75b-2k-v1', 'mcp_tools_schemas_abstention', 'MCP tools, schemas and abstention', 0.05, 'skills'), ('mcp-100m-stage2-17b-4k-v1', 'code_json_dev_qa', 'Code, JSON and developer Q&A', 0.28, 'skills'), ('mcp-100m-stage2-17b-4k-v1', 'curated_english_qa_au', 'Curated English Q&A (Australia)', 0.15, 'english'), ('mcp-100m-stage2-17b-4k-v1', 'math_crisp_reasoning', 'Maths and crisp reasoning', 0.17, 'skills'), ('mcp-100m-stage2-17b-4k-v1', 'long_context_retrieval', 'Long-context retrieval', 0.2, 'knowledge'), ('mcp-100m-stage2-17b-4k-v1', 'mcp_tools_schemas_abstention', 'MCP tools, schemas and abstention', 0.2, 'skills'), ('mcp-100m-stage3-8b-8k-v1', 'code_json_dev_qa', 'Code, JSON and developer Q&A', 0.22, 'skills'), ('mcp-100m-stage3-8b-8k-v1', 'curated_english_qa_au', 'Curated English Q&A (Australia)', 0.13, 'english'), ('mcp-100m-stage3-8b-8k-v1', 'math_crisp_reasoning', 'Maths and crisp reasoning', 0.15, 'skills'), ('mcp-100m-stage3-8b-8k-v1', 'long_context_retrieval', 'Long-context retrieval', 0.25, 'knowledge'), ('mcp-100m-stage3-8b-8k-v1', 'mcp_tools_schemas_abstention', 'MCP tools, schemas and abstention', 0.25, 'skills'), ('mcp-100m-stage4a-sft-300m', 'stage4a-sft-300m', '', 1.0, 'skills'), ('mcp-100m-stage4a5-dpo-15k', 'stage4a5-dpo-15k', '', 1.0, 'skills'), ('mcp-100m-stage4b-rlvr-10k', 'stage4b-rlvr-10k', '', 1.0, 'skills')]
LINKS = [('100m', 3, 1, 'mcp-100m-stage1-75b-2k-v1'), ('100m', 3, 2, 'mcp-100m-stage3-8b-8k-v1'), ('100m', 3, 3, 'mcp-100m-stage2-17b-4k-v1'), ('100m', 3, 4, 'mcp-100m-stage3-8b-8k-v1'), ('100m', 3, 5, 'mcp-100m-stage4a-sft-300m'), ('100m', 3, 6, 'mcp-100m-stage4a5-dpo-15k'), ('100m', 3, 7, 'mcp-100m-stage4b-rlvr-10k')]
MANIFEST ="az://thorp-shards/sources/mcp-100m-v2/manifest_100b_4stage.json"


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE library.corpus_builds (
            id text PRIMARY KEY,
            name text NOT NULL,
            kind text NOT NULL CHECK (kind IN ('pretrain','sft','simpo','rlvr')),
            asset_uri text NOT NULL,
            asset_prefix text NOT NULL DEFAULT '',
            tokeniser_id text NOT NULL REFERENCES library.tokenisers(id) ON DELETE RESTRICT,
            tokens bigint,
            documents bigint,
            manifest_uri text,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE library.corpus_build_sources (
            corpus_build_id text NOT NULL REFERENCES library.corpus_builds(id) ON DELETE CASCADE,
            source_key text NOT NULL,
            label text NOT NULL DEFAULT '',
            share double precision NOT NULL CHECK (share > 0 AND share <= 1),
            wing_key text REFERENCES library.wings(key),
            room_key text REFERENCES library.rooms(key),
            bookcase_key text REFERENCES library.bookcases(key),
            PRIMARY KEY (corpus_build_id, source_key)
        )
        """
    )
    conn = op.get_bind()
    for b in BUILDS:
        conn.execute(
            text(
                "insert into library.corpus_builds "
                "(id,name,kind,asset_uri,asset_prefix,tokeniser_id,tokens,documents,manifest_uri) "
                "select CAST(:id AS text), CAST(:name AS text), CAST(:kind AS text), "
                "CAST(:asset_uri AS text), CAST(:asset_prefix AS text), CAST(:tokeniser_id AS text), "
                "CAST(:tokens AS bigint), CAST(:documents AS bigint), CAST(:manifest AS text) "
                "where exists (select 1 from library.tokenisers where id = CAST(:tokeniser_id AS text)) "
                "on conflict (id) do nothing"
            ),
            dict(zip(("id","name","kind","asset_uri","asset_prefix","tokeniser_id","tokens","documents"), b, strict=True), manifest=MANIFEST),
        )
    for s in SOURCES:
        conn.execute(
            text(
                "insert into library.corpus_build_sources "
                "(corpus_build_id,source_key,label,share,wing_key) "
                "select CAST(:build AS text), CAST(:key AS text), CAST(:label AS text), "
                "CAST(:share AS double precision), CAST(:wing AS text) "
                "where exists (select 1 from library.corpus_builds where id = CAST(:build AS text)) "
                "and (CAST(:wing AS text) is null "
                "     or exists (select 1 from library.wings where key = CAST(:wing AS text))) "
                "on conflict (corpus_build_id, source_key) do nothing"
            ),
            dict(zip(("build","key","label","share","wing"), s, strict=True)),
        )
    op.execute("ALTER TABLE fleet.charter_stages ADD COLUMN corpus_build_id text")
    op.execute("ALTER TABLE fleet.charter_stages DISABLE TRIGGER USER")
    for charter, version, ordinal, build in LINKS:
        conn.execute(
            text("update fleet.charter_stages set corpus_build_id=:b where charter=:c and version=:v and ordinal=:o"),
            {"c": charter, "v": version, "o": ordinal, "b": build},
        )
    op.execute("ALTER TABLE fleet.charter_stages ENABLE TRIGGER USER")
    op.execute("ALTER TABLE fleet.charter_stages ALTER COLUMN corpus_build_id SET NOT NULL")
    op.execute(
        "ALTER TABLE fleet.charter_stages ADD CONSTRAINT charter_stages_corpus_build_id_fkey "
        "FOREIGN KEY (corpus_build_id) REFERENCES library.corpus_builds(id) ON DELETE RESTRICT"
    )
    op.execute("CREATE INDEX charter_stages_corpus_build_idx ON fleet.charter_stages (corpus_build_id)")


def downgrade() -> None:
    op.execute("DROP INDEX fleet.charter_stages_corpus_build_idx")
    op.execute("ALTER TABLE fleet.charter_stages DROP CONSTRAINT charter_stages_corpus_build_id_fkey")
    op.execute("ALTER TABLE fleet.charter_stages DROP COLUMN corpus_build_id")
    op.execute("DROP TABLE library.corpus_build_sources")
    op.execute("DROP TABLE library.corpus_builds")
