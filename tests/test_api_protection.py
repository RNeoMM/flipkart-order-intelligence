import asyncio

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from backend.security import ApiProtectionMiddleware


def make_app(**limits):
    app = FastAPI()
    app.add_middleware(ApiProtectionMiddleware, **limits)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                       allow_methods=["*"], allow_headers=["*"])

    @app.get('/health')
    def health():
        return {"ok": True}

    @app.post('/api/chat')
    @app.post('/api/return-risk')
    async def echo(request: Request):
        return await request.json()

    @app.post('/api/classify-image')
    async def image(file: UploadFile = File(...)):
        return {"size": len(await file.read())}

    return app


def test_normal_json():
    with TestClient(make_app()) as c:
        assert c.post('/api/chat', json={"message": "hello"}).json() == {"message": "hello"}


def test_normal_multipart():
    with TestClient(make_app()) as c:
        r = c.post('/api/classify-image', files={"file": ("demo.jpg", b"abc", "image/jpeg")})
        assert r.status_code == 200
        assert r.json() == {"size": 3}


def test_chat_rate_limit_and_cors():
    with TestClient(make_app(chat_per_client=2, window_seconds=3600)) as c:
        for _ in range(2):
            assert c.post('/api/chat', json={}).status_code == 200
        r = c.post('/api/chat', json={}, headers={"Origin": "http://localhost:5173"})
        assert r.status_code == 429
        assert int(r.headers['Retry-After']) >= 1
        assert r.headers['access-control-allow-origin'] == 'http://localhost:5173'
        assert c.get('/health').status_code == 200
        assert c.post('/api/return-risk', json={}).status_code == 200


def test_global_rate_limit():
    with TestClient(make_app(global_limit=1, window_seconds=3600)) as c:
        assert c.post('/api/return-risk', json={}).status_code == 200
        assert c.post('/api/chat', json={}).status_code == 429


def test_large_json_rejected():
    with TestClient(make_app(json_bytes=128)) as c:
        assert c.post('/api/chat', json={'message': 'a' * 300}).status_code == 413
        assert c.post('/api/chat', json={'message': 'ok'}).status_code == 200


def test_large_multipart_rejected():
    with TestClient(make_app(upload_bytes=512)) as c:
        r = c.post('/api/classify-image', files={'file': ('x.jpg', b'a' * 1000, 'image/jpeg')})
        assert r.status_code == 413


def test_chunked_body_without_content_length():
    async def run():
        invoked = False
        async def downstream(scope, receive, send):
            nonlocal invoked
            invoked = True
        middleware = ApiProtectionMiddleware(downstream, json_bytes=8)
        scope = {"type": "http", "method": "POST", "path": "/api/chat", "headers": [], "client": ("test", 1)}
        chunks = iter([{"type": "http.request", "body": b"12345", "more_body": True},
                       {"type": "http.request", "body": b"67890", "more_body": False}])
        output = []
        async def receive():
            return next(chunks)
        async def send(msg):
            output.append(msg)
        await middleware(scope, receive, send)
        assert output[0]["status"] == 413
        assert not invoked
        assert middleware.active == 0
    asyncio.run(run())


def test_cors_preflight():
    with TestClient(make_app()) as c:
        r = c.options('/api/chat', headers={'Origin': 'http://localhost:5173', 'Access-Control-Request-Method': 'POST'})
        assert r.status_code == 200
        assert r.headers['access-control-allow-origin'] == 'http://localhost:5173'


def test_installed_app_middleware():
    import torch
    from backend.main import app
    classes = [m.cls for m in app.user_middleware]
    assert ApiProtectionMiddleware in classes
    assert CORSMiddleware in classes
    assert classes.index(CORSMiddleware) < classes.index(ApiProtectionMiddleware)
