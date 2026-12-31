"""FastAPI gateway serving the IETF Protocol Spec Drift & RFC Compliance Hybrid-RAG Lab."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from agent.ingestion_graph import REVIEW_QUEUE_PATH
from agent.query_graph import build_query_graph, run_compliance_query
from agent.scaffolds import ComplianceBrief
from api.middleware import (
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    SecurityAndContextMiddleware,
)
from api.schemas import ComplianceCheckRequest, ComplianceCheckResponse
from config.logging import configure_logging, get_request_id
from config.settings import Settings, get_settings
from knowledge.graph_store import GraphStore
from knowledge.rag_benchmark import METRICS_PATH
from knowledge.rag_store import RAGStore
from mcp_server.resilience import close_shared_http_client

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"
logger = structlog.get_logger("api.main")


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create configured FastAPI instance with preloaded ontology and RAG stores."""
    settings = settings_override or get_settings()
    configure_logging(settings.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ready = False
        graph_store = GraphStore()
        rag_store = RAGStore()
        query_graph = build_query_graph(graph_store, rag_store)

        metrics: dict[str, Any] = {}
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

        review_queue: list[dict[str, Any]] = []
        if REVIEW_QUEUE_PATH.exists():
            review_queue = json.loads(REVIEW_QUEUE_PATH.read_text(encoding="utf-8"))

        app.state.graph_store = graph_store
        app.state.rag_store = rag_store
        app.state.query_graph = query_graph
        app.state.benchmark_metrics = metrics
        app.state.review_queue = review_queue
        app.state.settings = settings
        app.state.ready = True

        logger.info(
            "startup_complete",
            app_env=settings.APP_ENV,
            llm_mode=settings.LLM_MODE,
            triples=graph_store.triple_count,
            chunks=rag_store.chunk_count,
            review_tickets=len(review_queue),
        )
        try:
            yield
        finally:
            app.state.ready = False
            await close_shared_http_client()
            logger.info("shutdown_complete")

    app = FastAPI(
        title="IETF Protocol Spec Drift & RFC Compliance Hybrid-RAG Lab",
        version="0.1.0",
        docs_url="/api/docs" if settings.APP_ENV != "prod" else None,
        redoc_url=None,
        lifespan=lifespan,
    )

    # Middleware order: outermost runs first.
    app.add_middleware(RateLimitMiddleware, rpm=settings.RATE_LIMIT_RPM)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.MAX_REQUEST_BYTES)
    app.add_middleware(SecurityAndContextMiddleware, allowed_origins=settings.CORS_ORIGINS)

    FastAPIInstrumentor.instrument_app(app)

    @app.get("/", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        if not INDEX_HTML.exists():
            raise HTTPException(status_code=404, detail="Lab UI asset missing.")
        return FileResponse(INDEX_HTML, media_type="text/html; charset=utf-8")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        ready = bool(getattr(request.app.state, "ready", False))
        if not ready:
            return JSONResponse(status_code=503, content={"status": "starting"})
        graph_store: GraphStore = request.app.state.graph_store
        rag_store: RAGStore = request.app.state.rag_store
        if graph_store.triple_count <= 0 or rag_store.chunk_count <= 0:
            return JSONResponse(status_code=503, content={"status": "uninitialized"})
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "triples": graph_store.triple_count,
                "chunks": rag_store.chunk_count,
                "llm_mode": request.app.state.settings.LLM_MODE,
            },
        )

    @app.post("/api/v1/compliance/check", response_model=ComplianceCheckResponse)
    async def compliance_check(
        payload: ComplianceCheckRequest,
        request: Request,
    ) -> ComplianceCheckResponse:
        t0 = time.perf_counter()
        query_graph = request.app.state.query_graph
        state = await run_compliance_query(query_graph, payload.query, mode=payload.mode)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        brief = ComplianceBrief.model_validate(state["final_brief"])
        edges = list(state.get("graph_lifecycle", {}).get("edges", []))
        traces = list(state.get("node_traces", []))
        req_id = get_request_id() or ""

        logger.info(
            "compliance_check_complete",
            mode=payload.mode,
            bcp14_level=brief.bcp14_level,
            abstained=brief.abstained,
            superseded_count=len(brief.superseded_clauses),
            latency_ms=elapsed_ms,
        )
        return ComplianceCheckResponse(
            request_id=req_id,
            mode=payload.mode,
            brief=brief,
            lifecycle_edges=edges,
            node_traces=traces,
            latency_ms=elapsed_ms,
        )

    @app.get("/api/v1/benchmarks")
    async def get_benchmarks(request: Request) -> dict[str, Any]:
        metrics: dict[str, Any] = request.app.state.benchmark_metrics
        return metrics

    @app.get("/api/v1/ontology/stats")
    async def get_ontology_stats(request: Request) -> dict[str, Any]:
        graph_store: GraphStore = request.app.state.graph_store
        review_queue: list[dict[str, Any]] = request.app.state.review_queue
        stats = await graph_store.get_stats()
        stats["review_queue_count"] = len(review_queue)
        stats["review_queue"] = review_queue
        return stats

    return app


app = create_app()
