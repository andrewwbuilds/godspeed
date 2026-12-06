from server import codegen


def test_generated_openapi_and_ts_client_are_up_to_date():
    stale = [str(p) for p, text in codegen.outputs().items()
             if not p.exists() or p.read_text() != text]
    assert not stale, f"run `python -m server.codegen`; stale: {stale}"


def test_openapi_covers_brief_endpoints():
    doc = codegen.openapi_doc()
    paths = doc["paths"]
    for p, method in [
        ("/worlds", "post"), ("/worlds", "get"), ("/worlds/{world_id}", "get"),
        ("/worlds/{world_id}/start", "post"), ("/worlds/{world_id}/pause", "post"),
        ("/worlds/{world_id}/step", "post"), ("/worlds/{world_id}/speed", "post"),
        ("/worlds/{world_id}/snapshot", "get"), ("/worlds/{world_id}/agents/{agent_id}", "get"),
        ("/worlds/{world_id}/events", "get"), ("/worlds/{world_id}/interventions", "post"),
        ("/worlds/{world_id}/checkpoints", "post"), ("/worlds/{world_id}/restore", "post"),
        ("/worlds/{world_id}/fork", "post"), ("/worlds/{world_id}/analytics", "get"),
        ("/worlds/{world_id}/genealogy", "get"), ("/worlds/{world_id}/communications", "get"),
        ("/worlds/{world_id}/communities", "get"), ("/worlds/{world_id}/technologies", "get"),
        ("/experiments", "post"), ("/experiments/{experiment_id}", "get"),
    ]:
        assert method in paths[p], (p, method)
    assert "StreamEnvelope" in doc["components"]["schemas"]
    assert "/worlds/{world_id}/stream" in doc["x-websocket"]
