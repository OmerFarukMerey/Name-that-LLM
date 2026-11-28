"""Run a kaggle CLI command with an in-memory access token (credentials.json untouched, token never printed).

The token comes from kgltoken.access_token: the caller's KAGGLE_API_TOKEN, else the cached one while valid.
"""
import os, subprocess, sys
from kgltoken import access_token
env = dict(os.environ, KAGGLE_API_TOKEN=access_token())
sys.exit(subprocess.run(["kaggle", *sys.argv[1:]], env=env).returncode)
