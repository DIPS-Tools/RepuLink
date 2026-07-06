"""Add keycloak_sub to user, make hashed_password nullable

Revision ID: 20260624_add_keycloak_sub
Revises: 20251211_add_endorsement_table
Create Date: 2026-06-24 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = "20260624_add_keycloak_sub"
down_revision = "20251211_add_endorsement_table"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("user", sa.Column("keycloak_sub", sa.String(length=255), nullable=True))
    op.create_index("ix_user_keycloak_sub", "user", ["keycloak_sub"], unique=True)
    op.alter_column("user", "hashed_password", existing_type=sa.String(), nullable=True)


def downgrade():
    op.alter_column("user", "hashed_password", existing_type=sa.String(), nullable=False)
    op.drop_index("ix_user_keycloak_sub", table_name="user")
    op.drop_column("user", "keycloak_sub")
