"""Run any command with a Kaggle access token in KAGGLE_API_TOKEN (credentials.json untouched, token never printed).

    python kglrun.py <command> [args...]      e.g. python kglrun.py python script.py user/slug V28

The token comes from kgltoken.access_token (reused while valid, not generated per call).
"""
import os, subprocess, sys
from kgltoken import access_token
env = dict(os.environ, KAGGLE_API_TOKEN=access_token())
sys.exit(subprocess.run(sys.argv[1:], env=env).returncode)
