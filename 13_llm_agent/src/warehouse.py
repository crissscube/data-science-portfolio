"""Snowflake connection helper shared by the loader and the agent."""

from __future__ import annotations

import snowflake.connector
from cryptography.hazmat.primitives import serialization

import config

# Role the agent runs under: SELECT-only grants on the BDG2 schema. Even if the
# model writes a DELETE, the warehouse itself refuses it -- the SQL guard in
# the agent is a second line of defence, not the only one.
AGENT_ROLE = "AGENT_READER"


def _private_key_der() -> bytes:
    pem = config.SNOWFLAKE_PRIVATE_KEY_PATH.read_bytes()
    key = serialization.load_pem_private_key(pem, password=None)
    return key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def connect(role: str | None = None, with_database: bool = True):
    """Open a connection; role=None uses the user's default role."""
    missing = [n for n in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER") if not getattr(config, n)]
    if missing:
        raise RuntimeError(f"Set {', '.join(missing)} in 13_llm_agent/.env")
    params = dict(
        account=config.SNOWFLAKE_ACCOUNT,
        user=config.SNOWFLAKE_USER,
        private_key=_private_key_der(),
        warehouse=config.SNOWFLAKE_WAREHOUSE,
    )
    if role:
        params["role"] = role
    if with_database:
        params["database"] = config.SNOWFLAKE_DATABASE
        params["schema"] = config.SNOWFLAKE_SCHEMA
    conn = snowflake.connector.connect(**params)
    if role:
        # New Snowflake users default to DEFAULT_SECONDARY_ROLES = ('ALL'), which
        # silently adds every granted role -- ACCOUNTADMIN included -- on top of
        # the primary one. Found the hard way: a test DELETE under AGENT_READER
        # succeeded. Pinning the session to its primary role makes the grant
        # the real boundary.
        conn.cursor().execute("USE SECONDARY ROLES NONE")
    return conn
