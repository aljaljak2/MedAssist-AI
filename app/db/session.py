from collections.abc import AsyncIterator

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.db.models import Base


def create_engine(database_url: str) -> AsyncEngine:
    return create_async_engine(database_url, pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


def _add_missing_columns(conn: Connection) -> None:
    # create_all never alters existing tables; add columns introduced after the first release.
    columns = {c["name"] for c in inspect(conn).get_columns("documents")}
    if "protected" not in columns:
        conn.execute(
            text("ALTER TABLE documents ADD COLUMN protected BOOLEAN NOT NULL DEFAULT FALSE")
        )


async def init_db(engine: AsyncEngine) -> None:
    """Create tables if missing. A deliberate simplification: a production deployment would use
    Alembic migrations instead (listed under future work)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_add_missing_columns)


async def session_scope(factory: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    async with factory() as session:
        yield session
