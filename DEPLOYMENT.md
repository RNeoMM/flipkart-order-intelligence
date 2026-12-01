# Deployment notes

This configuration builds the existing React app and FastAPI app in a single CPU-only Linux container. The root URL serves React, and `/api/*`, `/health`, `/docs`, `/redoc`, and `/openapi.json` are routed to the existing backend. The development entry point `backend.main:app` is unchanged.

From the project root, with the existing virtual environment active:

```sh
python prepare_deploy.py
python -m pytest tests/ -q
```

The generated files pin selected direct dependencies to the Mac's installed versions. They are not a complete Linux lockfile. The CPU wheel and dependency availability must be verified by the Docker build. If any pin is unavailable, inspect the build error and test compatible versions rather than blindly upgrading scikit-learn or PyTorch (saved model compatibility matters).

With Docker running:

```sh
docker build --platform linux/amd64 -t order-intelligence:demo .
docker run --rm --name order-intelligence-demo -p 127.0.0.1:7860:7860 -e GEMINI_ENABLED=0 order-intelligence:demo
```

Visit `http://localhost:7860/` and verify the prediction, SHAP, classifiers, policy fallback, metrics, and guided demo. Run `docker stats --no-stream order-intelligence-demo` from another terminal after exercising the modules. Apple Silicon uses emulation for this amd64 build. A native ARM build can also be attempted, but CPU wheel availability may differ. The health endpoint verifies server availability, not every model. The first semantic retrieval request may download an embedding model unless it is cached; network access and model availability are needed for that path. Verify fallback behavior as well.

Gemini is disabled by default. Keep it disabled for an unrestricted public demo unless quota, cost and abuse controls are adequate. If enabling it, use a rotated API key injected only through the hosting provider's server-side secret settings. Never place a key in a Vite variable, Docker build argument, or Git.

In-memory API protection is per process; the container uses one worker. Configure the hosting platform's request limits and trusted proxy behavior separately. Test real client isolation and global limits before public exposure. No authentication is included. The model is experimental, trained on synthetic orders, and is not an official Flipkart product or policy service.
