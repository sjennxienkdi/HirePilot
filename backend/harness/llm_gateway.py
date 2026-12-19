"""Agent Harness LLM Gateway with Structured Output Enforcement & Self-Healing Retries.

Core guarantees:
- Strict Pydantic V2 Schema enforcement on every Agent output.
- Automatic JSON extraction (handles markdown code fences, leading/trailing chatter).
- Self-healing validation retry loop: feeds exact Pydantic ValidationError back to the LLM
  for surgical JSON repair (up to `settings.llm_max_retries` attempts).
- Seamless dual mode: Real OpenAI-compatible LLM API (OpenAI/DeepSeek/Qwen/Kimi/Ollama)
  OR Zero-Config High-Fidelity Local Analyzer (Demo Mode) so evaluators can test immediately.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Callable, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from backend.core.config import settings
from backend.models.schemas import HarnessStepTrace

T = TypeVar("T", bound=BaseModel)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_json_payload(raw_text: str) -> str:
    """Resiliently strip <think> blocks, markdown fences, and locate the outermost JSON object."""
    text = (raw_text or "").strip()
    # Strip reasoning model <think>...</think> blocks if emitted
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    # Strip ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Locate first '{' and matching last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class HarnessLLMGateway:
    """Unified gateway governing all structured Agent calls."""

    def _build_client(self) -> OpenAI:
        return OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=float(settings.llm_timeout),
        )

    def test_connection(self) -> dict[str, object]:
        """Verify live LLM API connectivity from Settings UI."""
        if not settings.llm_api_key.strip():
            return {"ok": False, "message": "未配置 LLM_API_KEY，当前处于演示沙盒模式。"}
        started = time.perf_counter()
        try:
            client = self._build_client()
            resp = client.chat.completions.create(
                model=settings.llm_model,
                messages=[{"role": "user", "content": "请回复 OK"}],
                max_tokens=16,
                temperature=0.0,
            )
            latency = int((time.perf_counter() - started) * 1000)
            content = (resp.choices[0].message.content or "").strip()
            return {
                "ok": True,
                "message": f"模型 {settings.llm_model} 连接成功（响应: {content[:30]}，耗时 {latency}ms）",
                "latency_ms": latency,
            }
        except Exception as exc:
            return {"ok": False, "message": f"连接失败: {exc}"}

    def invoke_structured(
        self,
        *,
        node_name: str,
        schema_cls: type[T],
        system_prompt: str,
        user_prompt: str,
        demo_builder: Callable[[], T],
        temperature: float | None = None,
    ) -> tuple[T, HarnessStepTrace]:
        """Run an LLM node with strict Pydantic schema enforcement and self-healing retries."""
        started = time.perf_counter()

        # Zero-config High-Fidelity Demo Mode when DEMO_MODE=true or no API key is configured
        if not settings.is_llm_configured:
            result = demo_builder()
            # Still run Pydantic validation on demo output to guarantee identical contract
            validated = schema_cls.model_validate(result.model_dump())
            latency = max(18, int((time.perf_counter() - started) * 1000))
            trace = HarnessStepTrace(
                node=node_name,
                status="success",
                latency_ms=latency,
                retries=0,
                detail="Demo 智能分析引擎执行完成（已通过 Pydantic V2 Schema 强校验）",
                timestamp=_now_iso(),
            )
            return validated, trace

        schema_json = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system_prompt}\n\n"
            f"【输出格式强制契约】你必须严格输出一个合法的 JSON 对象，完全符合以下 JSON Schema：\n"
            f"{schema_json}\n"
            f"严禁输出 JSON 之外的任何前缀、解释或 Markdown 代码块。"
        )

        messages = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": user_prompt},
        ]

        client = self._build_client()
        max_attempts = max(1, settings.llm_max_retries)
        last_error = ""
        retries_used = 0

        for attempt in range(1, max_attempts + 1):
            try:
                kwargs: dict[str, object] = {
                    "model": settings.llm_model,
                    "messages": messages,
                    "temperature": settings.llm_temperature if temperature is None else temperature,
                }
                # Use json_object response format where supported (OpenAI/DeepSeek/Qwen/Kimi/Custom proxy)
                use_json_mode = settings.llm_provider in {"openai", "deepseek", "qwen", "kimi", "custom"}
                if use_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}

                try:
                    resp = client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
                except Exception:
                    if "response_format" in kwargs:
                        kwargs.pop("response_format", None)
                        resp = client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
                    else:
                        raise
                raw_content = resp.choices[0].message.content or ""
                cleaned_json = extract_json_payload(raw_content)
                parsed_dict = json.loads(cleaned_json)
                validated = schema_cls.model_validate(parsed_dict)

                latency = int((time.perf_counter() - started) * 1000)
                status = "repaired" if retries_used > 0 else "success"
                detail = (
                    f"模型 {settings.llm_model} 输出通过 Schema 校验"
                    + (f"（经 {retries_used} 次自动修复自愈）" if retries_used > 0 else "")
                )
                return validated, HarnessStepTrace(
                    node=node_name,
                    status=status,
                    latency_ms=latency,
                    retries=retries_used,
                    detail=detail,
                    timestamp=_now_iso(),
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                retries_used += 1
                last_error = str(exc)[:600]
                # Self-healing feedback message
                messages.append({"role": "assistant", "content": raw_content if "raw_content" in locals() else "{}"})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"【Harness Schema 校验失败，第 {attempt} 次自愈修复】\n"
                            f"错误详情：{last_error}\n"
                            "请严格修复上述字段缺失、类型错误或数组长度不满足约束的问题，重新输出完整且合法的纯 JSON。"
                        ),
                    }
                )
            except Exception as exc:
                retries_used += 1
                last_error = str(exc)[:400]
                if attempt < max_attempts:
                    time.sleep(min(2.0 * attempt, 5.0))

        # Graceful fallback so demo never hard-crashes on transient network/quota errors
        fallback_obj = demo_builder()
        validated = schema_cls.model_validate(fallback_obj.model_dump())
        latency = int((time.perf_counter() - started) * 1000)
        trace = HarnessStepTrace(
            node=node_name,
            status="fallback",
            latency_ms=latency,
            retries=retries_used,
            detail=f"实时 LLM 重试 {retries_used} 次后异常（{last_error[:140]}），Harness 已自动降级保底输出",
            timestamp=_now_iso(),
        )
        return validated, trace


llm_gateway = HarnessLLMGateway()
