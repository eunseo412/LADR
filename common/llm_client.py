"""
LLM 호출 래퍼.

지금은 OpenAI API만 실제로 사용하지만, provider="local"로 바꾸면 동일 인터페이스로
OpenAI 호환 로컬 서버(vLLM, Ollama --openai-compat 등)를 그대로 가리킬 수 있도록
OpenAI 클라이언트의 base_url만 교체하는 구조로 작성한다.
호출부(query_type_b/c 생성 스크립트)는 provider를 신경 쓸 필요 없이 LLMClient만 사용한다.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from tenacity import retry, stop_after_attempt, wait_exponential


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.3
    max_output_tokens: int = 500
    local_base_url: str = "http://localhost:8000/v1"
    local_model_name: str = "Qwen2.5-7B-Instruct"


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self._client = self._build_client()

    def _build_client(self):
        from openai import OpenAI

        if self.cfg.provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY 환경변수가 설정되어 있지 않습니다. "
                    "export OPENAI_API_KEY=... 로 설정 후 다시 실행하세요."
                )
            return OpenAI(api_key=api_key)
        elif self.cfg.provider == "local":
            # OpenAI-호환 엔드포인트를 가리키기만 하면 나머지 호출 코드는 동일하게 동작
            return OpenAI(base_url=self.cfg.local_base_url, api_key="not-needed")
        else:
            raise ValueError(f"unknown llm provider: {self.cfg.provider}")

    def _model_name(self) -> str:
        if self.cfg.provider == "openai":
            return self.cfg.model
        return self.cfg.local_model_name

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=30))
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model_name(),
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_output_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content.strip()


def build_llm_client_from_config(cfg) -> LLMClient:
    """config.yaml의 SimpleNamespace(cfg.llm)로부터 LLMClient를 생성하는 헬퍼."""
    llm_cfg = LLMConfig(
        provider=cfg.llm.provider,
        model=cfg.llm.model,
        temperature=cfg.llm.temperature,
        max_output_tokens=cfg.llm.max_output_tokens,
        local_base_url=cfg.llm.local_base_url,
        local_model_name=cfg.llm.local_model_name,
    )
    return LLMClient(llm_cfg)
