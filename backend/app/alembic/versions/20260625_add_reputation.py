"""Add reputation_score to user, create reputation_history table

Revision ID: 20260625_add_reputation
Revises: 20260624_add_keycloak_sub
Create Date: 2026-06-25 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = "20260625_add_reputation"
down_revision = "20260624_add_keycloak_sub"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "user",
        sa.Column("reputation_score", sa.Float(), nullable=False, server_default="0.0"),
    )

    op.create_table(
        "reputation_history",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("created_at", sa.TIMESTAMP(timezone=False), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["user.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_reputation_history_user_id", "reputation_history", ["user_id"])
    op.create_index("ix_reputation_history_created_at", "reputation_history", ["created_at"])
    op.create_index(
        "ix_reputation_history_user_id_created_at",
        "reputation_history",
        ["user_id", "created_at"],
    )


def downgrade():
    op.drop_index("ix_reputation_history_user_id_created_at", table_name="reputation_history")
    op.drop_index("ix_reputation_history_created_at", table_name="reputation_history")
    op.drop_index("ix_reputation_history_user_id", table_name="reputation_history")
    op.drop_table("reputation_history")
    op.drop_column("user", "reputation_score")
