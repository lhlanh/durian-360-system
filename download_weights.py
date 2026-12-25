"""Tải và kiểm tra tính toàn vẹn (SHA256) của 3 file trọng số YOLO từ Google Drive."""
from __future__ import annotations

import hashlib
import shutil
import re
import tempfile
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

# (tên file đích, Google Drive ID, kích thước byte, mã SHA256)
MODEL_SPECS: Dict[str, Tuple[str, str, int, str]] = {
    "size": (
        "size_yolov8s.pt",
        "10m_6aynH_3orq7tCON3w6VUWgm0i9ejD",
        22522026,
        "45dbb4443db3f2670f3884f8b5ce5dc756ae53797c3cb20171fc2d903ef1d1a4",
    ),
    "locule": (
        "locule_yolo11n.pt",
        "1dg6xuTzzi-aPw1C76YekSs9JJrbfo4UE",
        5474202,
        "bdee49d7fffb47a0f7ad9f2a3522e7c811f3d0aa872da8bb307ac2c0ea28a77a",
    ),
    "defect": (
        "defect_yolo26n.pt",
        "1-9cN4BwFT5m-OH_D-tel5Et3OP7cVc-3",
        5395333,
        "7a1501ee70999c847b385e30146d5432b1b8483a155c07061a901cda41c5103e",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_local_cache(workspace_root: Path, expected_sha256: str) -> Path | None:
    candidate_dirs = [
        workspace_root / "durian_ai_3models" / "weights",
        workspace_root / "ai_integration" / "weights",
    ]
    for folder in candidate_dirs:
        if not folder.is_dir():
            continue
        for pt_file in folder.glob("*.pt"):
            if pt_file.is_file() and sha256_file(pt_file) == expected_sha256:
                return pt_file
    return None


def _install_missing(dest: Path, drive_id: str, digest: str, workspace: Path) -> None:
    # Install only a verified, previously missing file. Never replace an existing model.
    cached = _find_local_cache(workspace, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        candidate = Path(tmp) / "verified.pt"
        if cached:
            shutil.copyfile(cached, candidate)
        else:
            url = f"https://drive.usercontent.google.com/download?id={drive_id}&export=download&confirm=t"
            with urllib.request.urlopen(url, timeout=60) as response, candidate.open("wb") as out:
                shutil.copyfileobj(response, out)
        if sha256_file(candidate) != digest:
            raise RuntimeError(f"SHA256 tải về không khớp cho {dest.name}")
        with candidate.open("rb") as source, dest.open("xb") as out:
            shutil.copyfileobj(source, out)


def ensure_weights(weights_dir: Path | None = None, *, models=None, config_dir=None,
                   install_missing=False) -> Dict[str, Path]:
    root = Path(__file__).resolve().parent
    target = Path(weights_dir) if weights_dir is not None else root / "weights"
    resolved = {}
    for key, (filename, drive_id, _, default_hash) in MODEL_SPECS.items():
        spec = models[key] if models is not None else {}
        path = Path(spec["weights"]).expanduser() if "weights" in spec else target / filename
        if not path.is_absolute() and "weights" in spec:
            path = Path(config_dir or root) / path
        digest = str(spec.get("sha256", default_hash)).lower()
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"SHA256 không hợp lệ cho {key}")
        if not path.exists() and install_missing and digest == default_hash:
            _install_missing(path, drive_id, digest, root.parent)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số {key} tại {path}")
        if sha256_file(path) != digest:
            raise RuntimeError(f"SHA256 không khớp cho {path}. Đã giữ nguyên tệp.")
        resolved[key] = path
    return resolved


def main() -> int:
    import argparse
    import yaml
    parser = argparse.ArgumentParser(description="Kiểm tra ba bộ trọng số theo cấu hình")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--install-missing", action="store_true", help="Chỉ tải trọng số gốc còn thiếu")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = ensure_weights(models=config["models"], config_dir=args.config.resolve().parent,
                           install_missing=args.install_missing)
    for key, path in paths.items():
        print(f"[OK] {key} {path.name} sha256={sha256_file(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
