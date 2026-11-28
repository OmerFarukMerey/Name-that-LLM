"""A Kaggle access token for the tools here (never printed, credentials.json untouched).

Order: KAGGLE_API_TOKEN from the environment (set by kglrun.py), then the access token cached in credentials.json while
it has 10+ minutes left, else a fresh one generated in memory. Generating one per call (twice per kglrun + kgl.py call)
hit GenerateAccessToken's rate limit: 429 for ~11 h on 2026-11-27/28.
"""
import os
from datetime import datetime, timedelta, timezone

from kagglesdk import KaggleClient
from kagglesdk.kaggle_creds import KaggleCredentials


def access_token():
    if os.environ.get("KAGGLE_API_TOKEN"):
        return os.environ["KAGGLE_API_TOKEN"]
    with KaggleClient() as client:
        creds = KaggleCredentials.load(client=client)
        exp = creds._access_token_expiration
        if creds._access_token and exp and exp > datetime.now(timezone.utc) + timedelta(minutes=10):
            return creds._access_token
        return creds.generate_access_token().token
