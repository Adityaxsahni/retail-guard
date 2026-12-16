"""Create/update the Hugging Face Docker Space from this repository (used by .github/workflows/deploy.yml).

    HF_TOKEN=hf_... STAFF_PINS=admin:...,supervisor:... python deploy/huggingface/push.py
"""
import os
import re
import secrets
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
SHIP = ["Dockerfile", "requirements-server.txt", "alembic.ini", "server", "edge", "nlp", "backend", "pos", "models",
        "web", "LICENSE"]
SKIP = re.compile(r"(__pycache__|node_modules|\.next|/out/|\.pyc$)")


def main():
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{os.environ.get('SPACE_NAME', 'retail-guard')}"
    host = re.sub(r"[^a-z0-9-]", "-", repo_id.lower().replace("/", "-"))
    url = f"https://{host}.hf.space"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    if os.environ.get("STAFF_PINS"):
        api.add_space_secret(repo_id, "STAFF_PINS", os.environ["STAFF_PINS"])
    else:
        print("::warning::STAFF_PINS secret is not set: the Space uses development PINs (admin 1111 ...)")
    # stable signing secrets for this Space (set once; sign-ins survive restarts)
    existing = {s for s in (api.get_space_variables(repo_id) or {})}
    if "SECRETS_SET" not in existing:
        api.add_space_secret(repo_id, "TOKEN_SECRET", secrets.token_urlsafe(32))
        api.add_space_secret(repo_id, "EDGE_SECRET", secrets.token_urlsafe(32))
        api.add_space_variable(repo_id, "SECRETS_SET", "1")
    api.add_space_variable(repo_id, "NEXT_PUBLIC_SITE_URL", url)

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        for name in SHIP:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, out / name, ignore=lambda d, files: [f for f in files
                                                                         if SKIP.search(f"{d}/{f}/")])
            elif src.is_file():
                shutil.copy2(src, out / name)
        shutil.copy2(ROOT / "deploy" / "huggingface" / "README.md", out / "README.md")
        api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="space", delete_patterns=["*"],
                          commit_message=f"Deploy {os.environ.get('GITHUB_SHA', 'local')[:7]}")
    print(f"Deployed {repo_id}: {url}")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(f"### Live: {url}\n\nSpace: https://huggingface.co/spaces/{repo_id}\n")


if __name__ == "__main__":
    main()
