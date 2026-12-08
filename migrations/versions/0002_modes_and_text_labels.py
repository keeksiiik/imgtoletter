"""Add recognition mode, make labels text and store top candidates.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("predictions") as batch:
        batch.add_column(sa.Column("mode", sa.String(16), nullable=False, server_default="digits"))
        batch.alter_column(
            "label",
            existing_type=sa.SmallInteger(),
            type_=sa.String(8),
            existing_nullable=False,
            postgresql_using="label::text",
        )
        batch.alter_column("probabilities", new_column_name="candidates")


def downgrade() -> None:
    with op.batch_alter_table("predictions") as batch:
        batch.alter_column("candidates", new_column_name="probabilities")
        batch.alter_column(
            "label",
            existing_type=sa.String(8),
            type_=sa.SmallInteger(),
            existing_nullable=False,
            postgresql_using="label::smallint",
        )
        batch.drop_column("mode")
