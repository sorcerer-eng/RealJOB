"""Load .env when running outside Docker (in Docker, compose passes the env vars)."""

from dotenv import load_dotenv

load_dotenv()  # never overrides variables that are already set
