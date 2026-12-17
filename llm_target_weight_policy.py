"""LangChain policy that returns continuous target portfolio weights."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class TargetWeightResponse(BaseModel):
    weights: list[float] = Field(description="One non-negative target weight per ticker")
    cash_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    reason: str | None = None


class LLMTargetWeightPolicy:
    def __init__(self, tickers: list[str], model=None, base_url=None, api_key=None, dry_run=False):
        self.tickers = tickers
        self.model_name = model or os.getenv("LLM_MODEL", "deepseek-flash")
        kimi = self.model_name in {"kimi-k2.5", "kimi-k2.6"}
        if self.model_name.startswith("kimi-") and not kimi:
            raise ValueError("Supported Kimi models: kimi-k2.5, kimi-k2.6")
        if kimi:
            self.base_url = "https://api.moonshot.cn/v1"
            self.api_key = api_key or os.getenv("MOONSHOT_API_KEY")
            if os.getenv("LLM_BASE_URL", "").rstrip("/") == self.base_url:
                self.api_key = self.api_key or os.getenv("LLM_API_KEY")
        else:
            self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
            self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        self.dry_run = dry_run
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.chain = None
        if not dry_run:
            if not self.api_key:
                if kimi:
                    raise RuntimeError("Set MOONSHOT_API_KEY for Kimi.")
                raise RuntimeError("Set LLM_API_KEY or DEEPSEEK_API_KEY before running.")
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_openai import ChatOpenAI

            options = {"temperature": 0.0, "max_tokens": 300}
            if self.model_name.startswith("qwen"):
                # Full-precision weights for 30 assets can exceed 300 tokens.
                options = {"temperature": 0.0, "extra_body": {"max_tokens": 1024}}
            if kimi:
                options = {
                    "temperature": 0.6 if self.model_name == "kimi-k2.5" else None,
                    "extra_body": {"thinking": {"type": "disabled"}, "max_tokens": 300},
                }
            llm = ChatOpenAI(
                model=self.model_name,
                api_key=self.api_key,
                base_url=self.base_url,
                **options,
                timeout=60,
                max_retries=2,
            )
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are a portfolio allocation decision module. Use only the supplied state. "
                    "Return JSON only in the form {{\"weights\": [w1, ..., w{n}]}}. "
                    "The array must contain exactly {n} non-negative numbers that sum to at most 1. "
                    "Any remaining allocation is cash. Do not return reasoning, markdown, or additional text.",
                ),
                ("human", "{state_json}"),
            ])
            self.chain = prompt | llm

    @staticmethod
    def _validated(text: str) -> dict[str, Any]:
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}|\[.*\]", text, flags=re.DOTALL)
            if not match:
                raise ValueError(f"LLM response is not valid JSON: {text[:300]}")
            obj = json.loads(match.group(0))
        if isinstance(obj, list):
            obj = {"weights": obj}
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object or array")
        if "weights" not in obj and "action" in obj:
            obj = {"weights": obj["action"]}
        validated = TargetWeightResponse.model_validate(obj)
        return validated.model_dump()

    def parse_response(self, raw: str, usage=None):
        obj = self._validated(raw)
        weights = np.asarray(obj["weights"], dtype=np.float32).reshape(-1)
        if len(weights) != len(self.tickers):
            raise ValueError(f"Expected {len(self.tickers)} weights, received {len(weights)}")
        weights = np.nan_to_num(weights, nan=0.0, posinf=1.0, neginf=0.0)
        weights = np.clip(weights, 0.0, 1.0)
        self.last_usage = usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        return weights, raw, self.last_usage

    def decide(self, state: dict[str, Any]):
        if self.dry_run:
            weights = np.ones(len(self.tickers), dtype=np.float32) / len(self.tickers)
            return weights, json.dumps({"weights": weights.tolist(), "dry_run": True}), self.last_usage
        assert self.chain is not None
        n = len(self.tickers)
        payload = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        totals = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        for attempt in range(1, 5):
            message = self.chain.invoke({"n": n, "state_json": payload})
            for key, count in self._usage(message).items():
                totals[key] += count
            raw = getattr(message, "content", message)
            metadata = getattr(message, "response_metadata", None) or {}
            try:
                if metadata.get("finish_reason") == "length":
                    raise ValueError("Response truncated at output token limit")
                if not isinstance(raw, str):
                    raise ValueError("Expected JSON text")
                return self.parse_response(raw, {**totals, "attempts": attempt})
            except ValueError as exc:
                if attempt == 4:
                    raise
                print(f"Invalid allocation ({str(exc)[:100]}). Retrying {attempt}/3", flush=True)
                precision = ""
                if self.model_name.startswith("qwen"):
                    precision = f" Use at most {7-attempt} decimal places per weight."
                payload = json.dumps({
                    **state,
                    "format_reminder": (
                        f"Regenerate all {n} weights in assets order. Include 0 for every "
                        "unselected asset. Count the entries before returning JSON." + precision
                    ),
                    "weight_order": self.tickers,
                }, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _usage(message):
        usage = getattr(message, "usage_metadata", None) or {}
        metadata = getattr(message, "response_metadata", None) or {}
        token_usage = metadata.get("token_usage") or {}
        return {
            "prompt_tokens": int(usage.get("input_tokens", token_usage.get("prompt_tokens", 0)) or 0),
            "completion_tokens": int(usage.get("output_tokens", token_usage.get("completion_tokens", 0)) or 0),
            "total_tokens": int(usage.get("total_tokens", token_usage.get("total_tokens", 0)) or 0),
        }
