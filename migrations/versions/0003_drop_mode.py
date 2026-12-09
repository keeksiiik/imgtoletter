"""Drop the recognition mode column: only the unified model is left.

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("predictions") as batch:
        batch.drop_column("mode")


def downgrade() -> None:
    with op.batch_alter_table("predictions") as batch:
        batch.add_column(sa.Column("mode", sa.String(16), nullable=False, server_default="all"))
