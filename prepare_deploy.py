from importlib.metadata import version
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def write_requirements(path, packages, strip_local=False):
    lines = []
    for name in packages:
        installed = version(name)
        if strip_local:
            installed = installed.split("+", 1)[0]
        lines.append(f"{name}=={installed}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    for rel in [
        "backend/main.py", "backend/deploy.py", "frontend-react/package-lock.json",
        "part1/models/return_risk_model.pkl", "part1/models/return_risk_metadata.json",
        "part1/reports/return_risk_evaluation.json", "part1/reports/return_risk_global_shap.json",
        "part1/reports/return_risk_feature_importance.json", "part2/models/product_classifier.pt",
        "part2/ecommerce/models/ecommerce_classifier.pt", "part3/data/policy_kb.json",
    ]:
        if not (ROOT / rel).is_file():
            raise SystemExit(f"Missing required file: {rel}")

    write_requirements(ROOT / "requirements-torch.txt", ["torch", "torchvision"], strip_local=True)
    write_requirements(ROOT / "requirements-deploy.txt", [
        "numpy", "pandas", "scipy", "scikit-learn", "joblib", "Pillow", "langgraph",
        "sentence-transformers", "transformers", "huggingface-hub", "safetensors",
        "faiss-cpu", "fastapi", "uvicorn", "pydantic", "python-multipart",
        "python-dotenv", "google-genai", "shap",
    ])
    write_requirements(ROOT / "requirements-dev.txt", ["pytest", "httpx"])

    ignore = ROOT / ".gitignore"
    original = ignore.read_text(encoding="utf-8") if ignore.exists() else ""
    patterns = ["node_modules/", ".pytest_cache/", ".DS_Store", "frontend-react/dist/", ".vscode/", "*.pem", "*.key"]
    additions = [p for p in patterns if p not in original.splitlines()]
    if additions:
        ignore.write_text(original.rstrip() + "\n\n" + "\n".join(additions) + "\n", encoding="utf-8")

    example = ROOT / ".env.example"
    if not example.exists():
        example.write_text("GEMINI_API_KEY=\nGEMINI_ENABLED=0\nGEMINI_MODEL=gemini-3.5-flash-lite\n", encoding="utf-8")

    files = subprocess.check_output(["git", "ls-files", "-c", "-o", "--exclude-standard", "-z"], cwd=ROOT).split(b"\0")
    print("Deployment requirements generated.")
    print("\nGit-visible files at least 50 MiB (review before committing):")
    large = []
    for raw in dict.fromkeys(files):
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="replace")
        path = ROOT / rel
        if path.is_file() and path.stat().st_size >= 50 * 1024**2:
            large.append((path.stat().st_size, rel))
    for size, rel in sorted(large, reverse=True):
        print(f"{size / 1024**2:.1f} MiB  {rel}")
    if not large:
        print("None")
    print("\nModel artifacts:")
    for folder in ["part1/models", "part2/models", "part2/ecommerce/models"]:
        for path in sorted((ROOT / folder).glob("*")):
            if path.is_file():
                print(f"{path.stat().st_size / 1024**2:.2f} MiB  {path.relative_to(ROOT)}")
    print("\nNo files committed. Review git status before pushing.")


if __name__ == "__main__":
    main()
