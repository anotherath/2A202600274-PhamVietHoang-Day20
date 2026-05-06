"""Tracing hooks with LangSmith and Langfuse support."""

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

from multi_agent_research_lab.core.config import get_settings


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Minimal span context with optional LangSmith/Langfuse augmentation."""
    started = perf_counter()
    span: dict[str, Any] = {"name": name, "attributes": attributes or {}, "duration_seconds": None}

    settings = get_settings()
    langsmith_run = None
    langfuse_span = None

    # --- LangSmith ---
    try:
        if settings.langsmith_api_key:
            from langsmith import Client
            from langsmith.run_trees import RunTree
            # Use explicit client to ensure API key is passed correctly
            ls_client = Client(api_key=settings.langsmith_api_key)
            langsmith_run = RunTree(
                name=name,
                run_type="chain",
                inputs=attributes or {},
                client=ls_client,
            )
            langsmith_run.post()
    except Exception:
        pass

    # --- Langfuse ---
    try:
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse import Langfuse
            lf = Langfuse(
                public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
                secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            )
            trace_id = os.getenv("_LANGFUSE_TRACE_ID")
            if trace_id is None:
                trace_id = str(uuid.uuid4())
                os.environ["_LANGFUSE_TRACE_ID"] = trace_id
                lf.api.ingestion.batch(
                    batch=[
                        {
                            "type": "trace-create",
                            "body": {
                                "id": trace_id,
                                "name": name,
                                "input": attributes or {},
                                "timestamp": _iso_now(),
                            },
                        }
                    ]
                )
            span_id = str(uuid.uuid4())
            lf.api.ingestion.batch(
                batch=[
                    {
                        "type": "span-create",
                        "body": {
                            "id": span_id,
                            "traceId": trace_id,
                            "name": name,
                            "input": attributes or {},
                            "startTime": _iso_now(),
                        },
                    }
                ]
            )
            langfuse_span = {"lf": lf, "trace_id": trace_id, "span_id": span_id}
    except Exception:
        pass

    try:
        yield span
    finally:
        duration = perf_counter() - started
        span["duration_seconds"] = duration

        if langsmith_run is not None:
            try:
                langsmith_run.end(outputs={"duration_seconds": duration})
                langsmith_run.patch()
            except Exception:
                pass

        if langfuse_span is not None:
            try:
                langfuse_span["lf"].api.ingestion.batch(
                    batch=[
                        {
                            "type": "span-update",
                            "body": {
                                "id": langfuse_span["span_id"],
                                "traceId": langfuse_span["trace_id"],
                                "output": {"duration_seconds": duration},
                                "endTime": _iso_now(),
                            },
                        }
                    ]
                )
            except Exception:
                pass


def _iso_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
