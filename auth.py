import os
import secrets

from pathlib import Path
from dotenv import load_dotenv
from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


API_KEY = os.getenv("MEDICAL_API_KEY")


api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)


def verify_api_key(
    api_key: str | None = Security(api_key_header)
):

    if not API_KEY:

        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured"
        )

    if not api_key:

        raise HTTPException(
            status_code=401,
            detail="API key is required"
        )

    if not secrets.compare_digest(
        api_key.encode("utf-8"),
        API_KEY.encode("utf-8")
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    return api_key