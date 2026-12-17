import hashlib
import json
import pytest
from scripts.deployment_preflight import inspect, BENCHMARK, INFERENCE, OPTIONAL
from src.copilot import llm_client, retrieval


def test_missing_required(tmp_path):
    assert set(inspect(tmp_path)['missing']) == set(BENCHMARK + INFERENCE)


def test_benchmark_only(tmp_path):
    for name in BENCHMARK:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'test')
    result = inspect(tmp_path, benchmark_only=True)
    assert not result['missing']
    assert set(result['files']) == set(BENCHMARK)
    assert all(f['sha256'] == hashlib.sha256(b'test').hexdigest() for f in result['files'].values())


def test_empty_file_missing(tmp_path):
    p = tmp_path / BENCHMARK[0]
    p.parent.mkdir(parents=True)
    p.touch()
    assert BENCHMARK[0] in inspect(tmp_path, True)['missing']


def test_optional_manifest(tmp_path):
    p = tmp_path / OPTIONAL[0]
    p.parent.mkdir(parents=True)
    p.write_bytes(b'portable')
    assert OPTIONAL[0] in inspect(tmp_path)['files']
    assert OPTIONAL[0] not in inspect(tmp_path)['missing']


class FakeResponse:
    def __init__(self, value): self.value = value
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self): return json.dumps(self.value).encode()


@pytest.mark.parametrize('base', [None, 'http://host.docker.internal:11434/'])
def test_ollama_endpoint_override(monkeypatch, base):
    if base is None:
        monkeypatch.delenv('AERON_OLLAMA_URL', raising=False)
    else:
        monkeypatch.setenv('AERON_OLLAMA_URL', base)
    expected = (base or 'http://127.0.0.1:11434').rstrip('/')
    calls = []
    def fake(req, timeout):
        calls.append(req.full_url)
        if req.full_url.endswith('/api/embed'):
            return FakeResponse({'embeddings': [[1.0]*768]})
        return FakeResponse({'message': {'content': '{"index": 0}'}})
    monkeypatch.setattr(llm_client.urllib.request, 'urlopen', fake)
    assert llm_client.select_evidence('q', ['passage']) == 0
    assert len(retrieval.embed(['q'])[0]) == 768
    assert llm_client.ask('qwen3:8b', 'context', 'q')['text']
    assert calls == [expected+'/api/chat', expected+'/api/embed', expected+'/api/chat']
