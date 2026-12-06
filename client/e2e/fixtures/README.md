# E2E analytics fixtures

Captured from a real server run so Playwright can exercise the analytics screens without starting
Python in CI:

```
GODSPEED_DATA_DIR=/tmp/gd .venv/bin/uvicorn server.app:app --port 8000
curl -X POST localhost:8000/worlds -d '{"adapter":"fixture","population":96,"height":32,"width":32,"seed":11,"tick_rate_hz":10}' -H 'content-type: application/json'
curl -X POST localhost:8000/worlds/4/init ; curl -X POST localhost:8000/worlds/4/start ; sleep 14
curl -X POST localhost:8000/worlds/4/pause
curl localhost:8000/worlds/4/analytics  > analytics.json        # and genealogy, communications, technologies
curl 'localhost:8000/worlds/4/events?limit=20' > events.json
curl 'localhost:8000/worlds/4/history/births?limit=80' > births.json
curl 'localhost:8000/branches?world_id=4' > branches.json
```

These are SYNTHETIC MOCK payloads produced by `emergence.api.analyze` on the fixture adapter. The
tests use them only to prove that charts, tables and evidence badges render; nothing here is a
scientific result and the files must not be quoted as one.
