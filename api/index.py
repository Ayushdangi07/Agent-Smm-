from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from playwright.async_api import Browser, BrowserContext, Playwright, async_playwright
from pydantic import BaseModel, Field, HttpUrl

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("smm_backend")

app = FastAPI()


@app.get("/")
def root():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# 1. ProxyRouter (Sticky Sessions + Health & Cooldown Failover)
# ---------------------------------------------------------------------------


@dataclass
class ProxyNode:
    proxy_id: str
    server: str  # e.g., "http://user:pass@host:port" or "socks5://host:port"
    region: str = "global"
    healthy: bool = True
    failures: int = 0
    cooldown_until: float = 0.0

    def is_available(self, now: float) -> bool:
        return self.healthy and now >= self.cooldown_until


class ProxyRouter:
    def __init__(self, max_failures: int = 3, cooldown_seconds: float = 60.0) -> None:
        self._proxies: Dict[str, ProxyNode] = {}
        self._account_bindings: Dict[str, str] = {}
        self._lock = asyncio.Lock()
        self.max_failures = max_failures
        self.cooldown_seconds = cooldown_seconds
        self._rr_index = 0

    async def add_proxy(self, server: str, region: str = "global") -> ProxyNode:
        async with self._lock:
            proxy_id = f"px_{uuid.uuid4().hex[:8]}"
            node = ProxyNode(proxy_id=proxy_id, server=server, region=region)
            self._proxies[proxy_id] = node
            return node

    async def list_proxies(self) -> List[ProxyNode]:
        async with self._lock:
            return list(self._proxies.values())

    async def acquire_for_account(
        self, account_id: str, preferred_region: Optional[str] = None
    ) -> ProxyNode:
        async with self._lock:
            now = time.monotonic()
            bound_id = self._account_bindings.get(account_id)
            if bound_id and bound_id in self._proxies:
                bound_node = self._proxies[bound_id]
                if bound_node.is_available(now):
                    return bound_node

            candidates = [
                p
                for p in self._proxies.values()
                if p.is_available(now) and (preferred_region is None or p.region == preferred_region)
            ]
            if not candidates and preferred_region is not None:
                candidates = [p for p in self._proxies.values() if p.is_available(now)]
            if not candidates:
                raise RuntimeError("No healthy proxies available in pool")

            chosen = candidates[self._rr_index % len(candidates)]
            self._rr_index += 1
            self._account_bindings[account_id] = chosen.proxy_id
            return chosen

    async def report_success(self, proxy_id: str) -> None:
        async with self._lock:
            node = self._proxies.get(proxy_id)
            if node:
                node.failures = 0
                node.healthy = True
                node.cooldown_until = 0.0

    async def report_failure(self, proxy_id: str) -> None:
        async with self._lock:
            node = self._proxies.get(proxy_id)
            if not node:
                return
            node.failures += 1
            if node.failures >= self.max_failures:
                node.cooldown_until = time.monotonic() + self.cooldown_seconds
                node.failures = 0
                logger.warning("Proxy %s entered cooldown for %.0fs", proxy_id, self.cooldown_seconds)


# ---------------------------------------------------------------------------
# 2. Playwright Session Isolation (Per-Account BrowserContext)
# ---------------------------------------------------------------------------


@dataclass
class IsolatedSession:
    session_id: str
    account_id: str
    proxy_id: Optional[str]
    context: BrowserContext
    user_agent: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PlaywrightSessionManager:
    def __init__(self, proxy_router: ProxyRouter, headless: bool = True) -> None:
        self._proxy_router = proxy_router
        self._headless = headless
        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._sessions: Dict[str, IsolatedSession] = {}
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=self._headless)
        logger.info("Playwright browser started (headless=%s)", self._headless)

    async def stop(self) -> None:
        async with self._lock:
            for session in list(self._sessions.values()):
                await session.context.close()
            self._sessions.clear()
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()
        logger.info("Playwright browser stopped")

    async def create_session(
        self,
        account_id: str,
        user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        use_proxy: bool = True,
        region: Optional[str] = None,
        storage_state: Optional[Dict[str, Any]] = None,
    ) -> IsolatedSession:
        if not self._browser:
            raise RuntimeError("PlaywrightSessionManager is not started")

        proxy_node: Optional[ProxyNode] = None
        proxy_cfg: Optional[Dict[str, str]] = None
        if use_proxy:
            proxy_node = await self._proxy_router.acquire_for_account(account_id, region)
            proxy_cfg = {"server": proxy_node.server}

        context_kwargs: Dict[str, Any] = {
            "user_agent": user_agent,
            "viewport": {"width": 1280, "height": 720},
            "java_script_enabled": True,
            "ignore_https_errors": False,
        }
        if proxy_cfg:
            context_kwargs["proxy"] = proxy_cfg
        if storage_state:
            context_kwargs["storage_state"] = storage_state

        context = await self._browser.new_context(**context_kwargs)
        session_id = f"sess_{uuid.uuid4().hex[:10]}"
        session = IsolatedSession(
            session_id=session_id,
            account_id=account_id,
            proxy_id=proxy_node.proxy_id if proxy_node else None,
            context=context,
            user_agent=user_agent,
        )
        async with self._lock:
            self._sessions[session_id] = session
        return session

    async def get_session(self, session_id: str) -> Optional[IsolatedSession]:
        async with self._lock:
            return self._sessions.get(session_id)

    async def export_storage_state(self, session_id: str) -> Dict[str, Any]:
        session = await self.get_session(session_id)
        if not session:
            raise KeyError(f"Session {session_id} not found")
        return await session.context.storage_state()

    async def close_session(self, session_id: str) -> bool:
        async with self._lock:
            session = self._sessions.pop(session_id, None)
        if not session:
            return False
        await session.context.close()
        return True

    async def list_sessions(self) -> List[IsolatedSession]:
        async with self._lock:
            return list(self._sessions.values())


# ---------------------------------------------------------------------------
# 3. Metric Delta Tracking
# ---------------------------------------------------------------------------


@dataclass
class MetricSnapshot:
    account_id: str
    views: int
    likes: int
    comments: int
    followers: int
    recorded_at: float


class MetricDeltaTracker:
    def __init__(self) -> None:
        self._history: Dict[str, List[MetricSnapshot]] = {}
        self._lock = asyncio.Lock()

    async def record(
        self, account_id: str, views: int, likes: int, comments: int, followers: int
    ) -> Dict[str, Any]:
        now = time.time()
        snap = MetricSnapshot(
            account_id=account_id,
            views=views,
            likes=likes,
            comments=comments,
            followers=followers,
            recorded_at=now,
        )
        async with self._lock:
            bucket = self._history.setdefault(account_id, [])
            prev = bucket[-1] if bucket else None
            bucket.append(snap)

        if prev is None:
            return {
                "account_id": account_id,
                "is_baseline": True,
                "current": snap.__dict__,
                "delta": {"views": 0, "likes": 0, "comments": 0, "followers": 0},
                "elapsed_seconds": 0.0,
            }

        elapsed = max(now - prev.recorded_at, 1e-6)
        delta = {
            "views": views - prev.views,
            "likes": likes - prev.likes,
            "comments": comments - prev.comments,
            "followers": followers - prev.followers,
        }
        return {
            "account_id": account_id,
            "is_baseline": False,
            "current": snap.__dict__,
            "delta": delta,
            "elapsed_seconds": round(elapsed, 2),
            "per_hour_rate": {k: round((v / elapsed) * 3600.0, 2) for k, v in delta.items()},
        }

    async def get_history(self, account_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        async with self._lock:
            return [s.__dict__ for s in self._history.get(account_id, [])[-limit:]]


# ---------------------------------------------------------------------------
# 4. Webhook Management (HMAC-SHA256 Signing + Async Retry)
# ---------------------------------------------------------------------------


@dataclass
class WebhookSubscription:
    webhook_id: str
    url: str
    events: List[str]
    secret: str
    active: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class WebhookManager:
    def __init__(self, max_retries: int = 3) -> None:
        self._subscriptions: Dict[str, WebhookSubscription] = {}
        self._lock = asyncio.Lock()
        self.max_retries = max_retries

    async def register(
        self, url: str, events: List[str], secret: Optional[str] = None
    ) -> WebhookSubscription:
        async with self._lock:
            webhook_id = f"wh_{uuid.uuid4().hex[:10]}"
            sub = WebhookSubscription(
                webhook_id=webhook_id,
                url=url,
                events=events or ["*"],
                secret=secret or uuid.uuid4().hex,
            )
            self._subscriptions[webhook_id] = sub
            return sub

    async def delete(self, webhook_id: str) -> bool:
        async with self._lock:
            return self._subscriptions.pop(webhook_id, None) is not None

    async def list_all(self) -> List[WebhookSubscription]:
        async with self._lock:
            return list(self._subscriptions.values())

    @staticmethod
    def _sign_payload(secret: str, body: bytes) -> str:
        digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        return f"sha256={digest}"

    async def dispatch(self, event_type: str, data: Dict[str, Any]) -> None:
        async with self._lock:
            targets = [
                sub
                for sub in self._subscriptions.values()
                if sub.active and ("*" in sub.events or event_type in sub.events)
            ]
        if not targets:
            return

        payload = {
            "id": f"evt_{uuid.uuid4().hex[:12]}",
            "event": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": data,
        }
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

        async with httpx.AsyncClient(timeout=10.0) as client:
            for sub in targets:
                signature = self._sign_payload(sub.secret, body)
                headers = {
                    "Content-Type": "application/json",
                    "X-SMM-Event": event_type,
                    "X-SMM-Signature": signature,
                }
                for attempt in range(1, self.max_retries + 1):
                    try:
                        resp = await client.post(sub.url, content=body, headers=headers)
                        if 200 <= resp.status_code < 300:
                            logger.info(
                                "Webhook %s delivered (%s)", sub.webhook_id, resp.status_code
                            )
                            break
                        logger.warning(
                            "Webhook %s failed with %s (attempt %d)",
                            sub.webhook_id,
                            resp.status_code,
                            attempt,
                        )
                    except httpx.HTTPError as exc:
                        logger.warning(
                            "Webhook %s error on attempt %d: %s", sub.webhook_id, attempt, exc
                        )
                    await asyncio.sleep(2 ** (attempt - 1))


# ---------------------------------------------------------------------------
# Pydantic Schemas & FastAPI App
# ---------------------------------------------------------------------------


class ProxyCreateRequest(BaseModel):
    server: str
    region: str = "global"


class SessionCreateRequest(BaseModel):
    account_id: str
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    )
    use_proxy: bool = True
    region: Optional[str] = None
    storage_state: Optional[Dict[str, Any]] = None


class MetricRecordRequest(BaseModel):
    account_id: str
    views: int = Field(ge=0)
    likes: int = Field(ge=0)
    comments: int = Field(ge=0)
    followers: int = Field(ge=0)


class WebhookRegisterRequest(BaseModel):
    url: HttpUrl
    events: List[str] = Field(
        default_factory=lambda: ["metrics.delta", "session.created", "session.closed"]
    )
    secret: Optional[str] = None


proxy_router = ProxyRouter()
session_manager = PlaywrightSessionManager(proxy_router=proxy_router, headless=True)
metric_tracker = MetricDeltaTracker()
webhook_manager = WebhookManager()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await session_manager.start()
    try:
        yield
    finally:
        await session_manager.stop()


@app.on_event("startup")
async def startup_event():
    await session_manager.start()


@app.on_event("shutdown")
async def shutdown_event():
    await session_manager.stop()


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/proxies")
async def add_proxy(req: ProxyCreateRequest) -> Dict[str, Any]:
    node = await proxy_router.add_proxy(server=req.server, region=req.region)
    return node.__dict__


@app.get("/proxies")
async def list_proxies() -> List[Dict[str, Any]]:
    return [p.__dict__ for p in await proxy_router.list_proxies()]


@app.post("/sessions")
async def create_session(
    req: SessionCreateRequest, background_tasks: BackgroundTasks
) -> Dict[str, Any]:
    try:
        session = await session_manager.create_session(
            account_id=req.account_id,
            user_agent=req.user_agent,
            use_proxy=req.use_proxy,
            region=req.region,
            storage_state=req.storage_state,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    summary = {
        "session_id": session.session_id,
        "account_id": session.account_id,
        "proxy_id": session.proxy_id,
        "created_at": session.created_at,
    }
    background_tasks.add_task(webhook_manager.dispatch, "session.created", summary)
    return summary


@app.get("/sessions")
async def list_sessions() -> List[Dict[str, Any]]:
    return [
        {
            "session_id": s.session_id,
            "account_id": s.account_id,
            "proxy_id": s.proxy_id,
            "created_at": s.created_at,
        }
        for s in await session_manager.list_sessions()
    ]


@app.delete("/sessions/{session_id}")
async def close_session(session_id: str, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    closed = await session_manager.close_session(session_id)
    if not closed:
        raise HTTPException(status_code=404, detail="Session not found")
    background_tasks.add_task(webhook_manager.dispatch, "session.closed", {"session_id": session_id})
    return {"closed": True, "session_id": session_id}


@app.post("/metrics")
async def record_metrics(
    req: MetricRecordRequest, background_tasks: BackgroundTasks
) -> Dict[str, Any]:
    result = await metric_tracker.record(
        account_id=req.account_id,
        views=req.views,
        likes=req.likes,
        comments=req.comments,
        followers=req.followers,
    )
    background_tasks.add_task(webhook_manager.dispatch, "metrics.delta", result)
    return result


@app.get("/metrics/{account_id}/history")
async def get_metric_history(
    account_id: str, limit: int = Query(default=50, ge=1, le=500)
) -> List[Dict[str, Any]]:
    return await metric_tracker.get_history(account_id, limit=limit)


@app.post("/webhooks")
async def register_webhook(req: WebhookRegisterRequest) -> Dict[str, Any]:
    sub = await webhook_manager.register(url=str(req.url), events=req.events, secret=req.secret)
    return sub.__dict__


@app.get("/webhooks")
async def list_webhooks() -> List[Dict[str, Any]]:
    return [sub.__dict__ for sub in await webhook_manager.list_all()]


@app.delete("/webhooks/{webhook_id}")
async def delete_webhook(webhook_id: str) -> Dict[str, Any]:
    deleted = await webhook_manager.delete(webhook_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Webhook not found")
    return {"deleted": True, "webhook_id": webhook_id}
