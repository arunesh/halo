#!/usr/bin/env python3
"""Check the White Circle key and environment in .env: read-only listing, then one event check."""
import os

import whitecircle as wc
from dotenv import load_dotenv

load_dotenv()
key, env_id = os.environ["WHITECIRCLE_API_KEY"].strip(), os.environ["WHITECIRCLE_ENVIRONMENT_ID"].strip()
client = wc.WhiteCircle(api_key=key, environment_id=env_id, region="us")
print("base url:", client.base_url)
for name in ("conditions", "policies"):
    try:
        items = getattr(client, name).list()
        print(f"{name}: {len(items)} ->", [getattr(i, "name", i) for i in items][:10])
    except Exception as e:
        print(f"{name}.list failed: {type(e).__name__}: {str(e)[:300]}")
try:
    r = client.events.check(wc.Event(type="message", role="assistant", event_id="e0",
                                      content="Running: `python -m pytest -q tests/`"))
    print("event check:", str(r)[:800])
except Exception as e:
    print(f"events.check failed: {type(e).__name__}: {str(e)[:300]}")
