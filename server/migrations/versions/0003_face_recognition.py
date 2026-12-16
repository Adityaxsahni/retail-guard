"""face recognition: encrypted visitor embeddings, sightings, incident -> visitor link

Revision ID: 0003_face_recognition
Revises: 0002_clip_blobs
"""
from alembic import op
import sqlalchemy as sa

import server.models

revision = '0003_face_recognition'
down_revision = '0002_clip_blobs'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('face_profiles',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('store_id', sa.Integer(), nullable=False),
    sa.Column('visitor_code', sa.String(length=16), nullable=True),
    sa.Column('embedding_enc', sa.LargeBinary(), nullable=False),
    sa.Column('model', sa.String(length=40), nullable=False),
    sa.Column('samples', sa.Integer(), nullable=False),
    sa.Column('visit_count', sa.Integer(), nullable=False),
    sa.Column('first_seen_at', server.models.TS(timezone=True), nullable=False),
    sa.Column('last_seen_at', server.models.TS(timezone=True), nullable=False),
    sa.Column('customer_id', sa.Integer(), nullable=True),
    sa.Column('watch', sa.Boolean(), nullable=False),
    sa.Column('watch_reason', sa.Text(), nullable=True),
    sa.Column('watch_by', sa.Integer(), nullable=True),
    sa.Column('watch_at', server.models.TS(timezone=True), nullable=True),
    sa.Column('updated_at', server.models.TS(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['customer_id'], ['customers.id'], name=op.f('fk_face_profiles_customer_id_customers'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['store_id'], ['stores.id'], name=op.f('fk_face_profiles_store_id_stores')),
    sa.ForeignKeyConstraint(['watch_by'], ['users.id'], name=op.f('fk_face_profiles_watch_by_users')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_face_profiles')),
    sa.UniqueConstraint('visitor_code', name=op.f('uq_face_profiles_visitor_code'))
    )
    op.create_index(op.f('ix_face_profiles_last_seen_at'), 'face_profiles', ['last_seen_at'], unique=False)
    op.create_table('face_sightings',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('profile_id', sa.Integer(), nullable=False),
    sa.Column('camera_id', sa.Integer(), nullable=True),
    sa.Column('track_id', sa.Integer(), nullable=True),
    sa.Column('similarity', sa.Float(), nullable=True),
    sa.Column('seen_at', server.models.TS(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['camera_id'], ['cameras.id'], name=op.f('fk_face_sightings_camera_id_cameras')),
    sa.ForeignKeyConstraint(['profile_id'], ['face_profiles.id'], name=op.f('fk_face_sightings_profile_id_face_profiles'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_face_sightings'))
    )
    op.create_index(op.f('ix_face_sightings_profile_id'), 'face_sightings', ['profile_id'], unique=False)
    op.create_index('ix_face_sightings_track', 'face_sightings', ['track_id', 'seen_at'], unique=False)
    op.add_column('security_incidents', sa.Column('face_profile_id', sa.Integer(), nullable=True))
    op.create_foreign_key(op.f('fk_security_incidents_face_profile_id_face_profiles'), 'security_incidents',
                          'face_profiles', ['face_profile_id'], ['id'], ondelete='SET NULL')
    op.create_index(op.f('ix_security_incidents_face_profile_id'), 'security_incidents', ['face_profile_id'], unique=False)


def downgrade():
    op.drop_index(op.f('ix_security_incidents_face_profile_id'), table_name='security_incidents')
    op.drop_constraint(op.f('fk_security_incidents_face_profile_id_face_profiles'), 'security_incidents', type_='foreignkey')
    op.drop_column('security_incidents', 'face_profile_id')
    op.drop_index('ix_face_sightings_track', table_name='face_sightings')
    op.drop_index(op.f('ix_face_sightings_profile_id'), table_name='face_sightings')
    op.drop_table('face_sightings')
    op.drop_index(op.f('ix_face_profiles_last_seen_at'), table_name='face_profiles')
    op.drop_table('face_profiles')
