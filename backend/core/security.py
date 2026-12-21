"""API Access Control, Feishu Callback Origin Verification, and Live-Write Guards."""

from __future__ import annotations

import ipaddress
from typing import Any

from fastapi import HTTPException, Request

from backend.core.config import settings, verify_secret_token


LOOPBACK_CLIENTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _is_loopback_request(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in LOOPBACK_CLIENTS


def _is_private_bridge_request(request: Request) -> bool:
    """Return True for loopback or RFC-1918/ULA Docker bridge client peers (never public internet IPs)."""
    host = (request.client.host if request.client else "").strip()
    if host in LOOPBACK_CLIENTS:
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private)
    except ValueError:
        return False


def _extract_api_token(request: Request) -> str:
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (request.headers.get("x-api-key") or "").strip()


def require_api_auth(request: Request) -> None:
    """Enforce API token authentication for protected endpoints (candidates, settings, CLI, Feishu ops)."""
    if settings.is_api_auth_enabled:
        provided = _extract_api_token(request)
        if not verify_secret_token(provided, settings.api_access_token):
            raise HTTPException(
                status_code=401,
                detail="未授权访问：请通过 Authorization: Bearer <token> 或 X-API-Key 请求头提供有效的 API_ACCESS_TOKEN。",
            )
        return

    # Local loopback-published Docker Compose mode: allow private bridge peers only when explicitly opted in
    if settings.allow_local_docker_no_auth and _is_private_bridge_request(request):
        return

    # Fail closed if server is exposed beyond loopback or client is remote while no API token is set
    if not settings.is_loopback_host or not _is_loopback_request(request):
        raise HTTPException(
            status_code=403,
            detail="安全拦截：服务非 127.0.0.1 绑定或存在外部访问，必须在服务端 .env 配置 API_ACCESS_TOKEN 后才允许调用受保护接口。",
        )


def verify_feishu_callback_origin(body: dict[str, Any], request: Request) -> None:
    """Verify Feishu webhook/callback authenticity using FEISHU_VERIFICATION_TOKEN (v1 & v2 schema)."""
    incoming_token = str(
        body.get("token")
        or (body.get("header") or {}).get("token")
        or ""
    ).strip()

    if settings.is_feishu_verification_configured:
        if not verify_secret_token(incoming_token, settings.feishu_verification_token):
            raise HTTPException(
                status_code=401,
                detail="飞书回调来源校验失败：Verification Token 缺失或不匹配。",
            )
        return

    # Without FEISHU_VERIFICATION_TOKEN configured, strictly refuse external webhook invocations
    if not settings.is_loopback_host or not _is_loopback_request(request):
        raise HTTPException(
            status_code=403,
            detail="安全拦截：服务端未配置 FEISHU_VERIFICATION_TOKEN，已拒绝外部来源的未验签飞书回调。",
        )


def enforce_live_cli_write_policy(dry_run: bool) -> None:
    """Server-side guard preventing clients from triggering live Feishu writes unless explicitly enabled."""
    if not dry_run and not settings.enable_live_feishu_cli_writes:
        raise HTTPException(
            status_code=403,
            detail="服务端安全策略拦截：当前未开启 ENABLE_LIVE_FEISHU_CLI_WRITES=true，禁止通过请求参数 dry_run=false 触发真实飞书写入操作。请保持预演模式或在服务端 .env 显式开启。",
        )
