"""clip bytes in the database (CLIP_STORE=db) for hosts without a persistent disk

Revision ID: 0002_clip_blobs
Revises: 0001_initial
"""
from alembic import op
import sqlalchemy as sa

revision = '0002_clip_blobs'
down_revision = '0001_initial'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('clip_blobs',
    sa.Column('clip_id', sa.Integer(), nullable=False),
    sa.Column('data', sa.LargeBinary(), nullable=False),
    sa.ForeignKeyConstraint(['clip_id'], ['incident_clips.id'], name=op.f('fk_clip_blobs_clip_id_incident_clips'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('clip_id', name=op.f('pk_clip_blobs'))
    )


def downgrade():
    op.drop_table('clip_blobs')
