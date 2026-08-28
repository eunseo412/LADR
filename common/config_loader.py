"""
공통 설정 로더.
모든 스크립트는 이 모듈을 통해 config.yaml을 읽는다.
경로는 config.yaml 위치를 기준으로 상대경로를 절대경로로 변환해준다.
"""
from __future__ import annotations
import os
import yaml
from pathlib import Path
from types import SimpleNamespace


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _to_namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_to_namespace(v) for v in d]
    return d


def load_config(config_path: str | Path = CONFIG_PATH) -> SimpleNamespace:
    config_path = Path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    base_dir = config_path.parent

    # paths 섹션의 상대경로를 절대경로로 변환, 필요한 디렉터리 생성
    if "paths" in raw:
        for k, v in raw["paths"].items():
            abs_path = (base_dir / v).resolve()
            raw["paths"][k] = str(abs_path)
            abs_path.mkdir(parents=True, exist_ok=True)

    for section in ("dataset", "embedding"):
        if section in raw and "cache_dir" in raw[section]:
            abs_path = (base_dir / raw[section]["cache_dir"]).resolve()
            raw[section]["cache_dir"] = str(abs_path)
            abs_path.mkdir(parents=True, exist_ok=True)

    cfg = _to_namespace(raw)
    return cfg


def get_env_api_key() -> str:
    """OpenAI API 키를 환경변수에서 읽는다. 로컬 모드에서는 사용하지 않아도 됨."""
    key = os.environ.get("OPENAI_API_KEY", "")
    return key
