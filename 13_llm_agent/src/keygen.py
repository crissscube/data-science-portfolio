"""Generate an RSA key pair for Snowflake key-pair authentication.

Writes the private key to keys/ (gitignored) and prints the one SQL statement
to run in a Snowsight worksheet so Snowflake accepts it. Refuses to overwrite
an existing key, so a working setup cannot be broken by running this twice.
"""

from __future__ import annotations

import sys

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

import config


def main() -> int:
    key_path = config.SNOWFLAKE_PRIVATE_KEY_PATH
    if key_path.exists():
        print(f"Key already exists at {key_path}; delete it first to regenerate.")
        return 1
    key_path.parent.mkdir(parents=True, exist_ok=True)

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_path.write_bytes(private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ))

    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode()
    # Snowflake wants the bare base64 body, without the PEM header lines.
    body = "".join(line for line in public_pem.splitlines() if "-----" not in line)

    user = config.SNOWFLAKE_USER or "<YOUR_USERNAME>"
    print(f"Private key written to {key_path}\n")
    print("Run this in a Snowsight worksheet:\n")
    print(f"ALTER USER \"{user}\" SET RSA_PUBLIC_KEY='{body}';")
    return 0


if __name__ == "__main__":
    sys.exit(main())
