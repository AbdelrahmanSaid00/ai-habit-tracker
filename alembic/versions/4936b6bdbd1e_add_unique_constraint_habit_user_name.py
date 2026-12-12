"""add_unique_constraint_habit_user_name

Revision ID: 4936b6bdbd1e
Revises: 15d65eff6e4e
Create Date: 2026-12-11 00:04:24.224237

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "4936b6bdbd1e"
down_revision: str | Sequence[str] | None = "15d65eff6e4e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("habits", schema=None) as batch_op:
        batch_op.create_unique_constraint("uq_habit_user_name", ["user_id", "name"])


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("habits", schema=None) as batch_op:
        batch_op.drop_constraint("uq_habit_user_name", type_="unique")
