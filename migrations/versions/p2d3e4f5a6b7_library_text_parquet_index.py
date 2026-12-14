"""The Library's texts in the cloud: Parquet files per source and an index from document to file and row group.

Revision ID: p2d3e4f5a6b7
Revises: n5c6d7e8f9a0
Create Date: 2026-12-09 10:30:00.000000

`library.text_files` is one row a Parquet file (zstd, one row a document, small row groups) in one of two tiers:
`public` (only documents whose licence may be read on the site and is commercial-permissive; what the API reads)
and `private` (every document: the backup of the external drive). `library.text_index` says, for a document in a
tier, which file holds it, which row group and which row in that group, so the API fetches one row group with a
single ranged read, and the sha1 it was exported at, so an export after a gather writes only what changed. Written by `backend/scripts/make/export_library_parquet.py`; read by
`thorp.corpus.library_cloud.text(doc_id)`.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "p2d3e4f5a6b7"
down_revision: str | Sequence[str] | None = "n5c6d7e8f9a0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "text_files",
        sa.Column("tier", sa.Text(), nullable=False),
        sa.Column("key", sa.Text(), nullable=False),  # relative to the tier's root, e.g. v1/fomc/part-00000.parquet
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("store_uri", sa.Text(), nullable=False, server_default=""),  # the tier's root when uploaded
        sa.Column("rows", sa.Integer(), nullable=False),
        sa.Column("row_groups", sa.Integer(), nullable=False),
        sa.Column("text_bytes", sa.BigInteger(), nullable=False),  # the documents' UTF-8 bytes before compression
        sa.Column("file_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.Column("zstd_level", sa.Integer(), nullable=False),
        sa.Column("written_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("tier", "key"),
        sa.CheckConstraint("tier IN ('public', 'private')", name="text_files_tier_check"),
        schema="library",
    )
    op.create_index("text_files_source_idx", "text_files", ["source"], schema="library")

    op.create_table(
        "text_index",
        sa.Column("document_id", sa.Text(), sa.ForeignKey("library.documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("tier", sa.Text(), nullable=False),
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("row_group", sa.Integer(), nullable=False),
        sa.Column("row_in_group", sa.Integer(), nullable=False),
        sa.Column("sha1", sa.Text(), nullable=False),  # what the incremental export keys on: the register's, else the file's
        sa.PrimaryKeyConstraint("document_id", "tier"),
        sa.ForeignKeyConstraint(
            ["tier", "key"], ["library.text_files.tier", "library.text_files.key"], ondelete="CASCADE"
        ),
        schema="library",
    )
    op.create_index("text_index_file_idx", "text_index", ["tier", "key"], schema="library")


def downgrade() -> None:
    op.drop_index("text_index_file_idx", table_name="text_index", schema="library")
    op.drop_table("text_index", schema="library")
    op.drop_index("text_files_source_idx", table_name="text_files", schema="library")
    op.drop_table("text_files", schema="library")
