"""SageMaker /invocations routing for the SGLang DLC.

SageMaker sends every InvokeEndpoint call to POST /invocations, and SGLang's own
/invocations handler only does OpenAI chat completions. That leaves models that
answer on other routes unreachable, such as Clef (Cloudflare/clef), whose joint
schema head answers only /v1/systemone. SGLang has no flag for adding ASGI
middleware (vLLM's --middleware), so this module installs one on SGLang's FastAPI
app and then runs `python -m sglang.launch_server` unchanged.

/invocations is rewritten to, first match wins:

1. The route a request names in its custom attributes, the same contract as the
   DLC vLLM images: InvokeEndpoint(CustomAttributes="route=/v1/systemone").
2. SAGEMAKER_INVOCATIONS_ROUTE, the endpoint-wide default from the model's
   environment.
3. /v1/systemone for a decision checkpoint, one with a joint schema head (Clef)
   or a pointer head (Kev), which SGLang refuses to serve on any other route.
4. Nothing: SGLang's own /invocations (chat completions) answers, as before.

Only the inference routes in ALLOWED_ROUTES can be reached this way. SGLang
also serves admin routes (weight updates, LoRA loading, profiling, cache control)
on the same port, and its API-key middleware picks a route's auth level from the
path before this rewrite runs, so an open rewrite would let anyone allowed to
call InvokeEndpoint reach them.

Usage (the SageMaker entrypoint does this):

    python3 /usr/local/bin/sagemaker_serve.py <sglang server args>

With --tokenizer-worker-num > 1, SGLang's HTTP workers import the app from
SGLANG_HTTP_SERVER_APP_PATH, so the launcher points that at this module's `app`,
which installs the middleware on import. This module must stay importable as
`sagemaker_serve` (the image puts /usr/local/bin on PYTHONPATH).
"""

import json
import logging
import os
import runpy
import sys

logger = logging.getLogger("sagemaker_route")

INVOCATIONS_PATH = "/invocations"
CUSTOM_ATTRIBUTES_HEADER = b"x-amzn-sagemaker-custom-attributes"
DEFAULT_ROUTE_ENV = "SAGEMAKER_INVOCATIONS_ROUTE"
DECISION_ROUTE = "/v1/systemone"

# SGLang inference routes /invocations may be rewritten to, all at SGLang's
# NORMAL auth level. Admin and control routes are left out on purpose.
ALLOWED_ROUTES = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/score",
        "/v1/classify",
        "/v1/decisions",
        "/v1/systemone",
        "/v1/audio/transcriptions",
        "/v1/tokenize",
        "/v1/detokenize",
        "/generate",
        "/encode",
        "/classify",
        "/tokenize",
        "/detokenize",
    }
)

_INSTALLED_FLAG = "dlc_sagemaker_route_installed"
_APP_PATH_ENV = "SGLANG_HTTP_SERVER_APP_PATH"
_APP_PATH = "sagemaker_serve:app"


def normalize_route(route: str) -> str:
    """Strip whitespace and add the leading slash a bare `v1/systemone` lacks."""
    route = route.strip()
    if route and not route.startswith("/"):
        route = "/" + route
    return route


def parse_route(headers) -> str | None:
    """Return the `route=` value of the custom attributes header, if any.

    Attributes are `key=value` items separated by commas or semicolons, for
    example `trace=abc,route=/v1/systemone`.
    """
    for key, value in headers:
        if key.lower() != CUSTOM_ATTRIBUTES_HEADER:
            continue
        for item in value.decode("latin-1").replace(";", ",").split(","):
            name, sep, route = item.partition("=")
            if sep and name.strip().lower() == "route":
                return normalize_route(route) or None
        return None
    return None


def configured_default_route() -> str | None:
    """The endpoint-wide default route, or None. Raises ValueError if not allowed."""
    route = normalize_route(os.environ.get(DEFAULT_ROUTE_ENV, ""))
    if not route:
        return None
    if route not in ALLOWED_ROUTES:
        raise ValueError(
            f"{DEFAULT_ROUTE_ENV}={route!r} is not a route /invocations can serve; "
            f"use one of: {', '.join(sorted(ALLOWED_ROUTES))}"
        )
    return route


def serves_decisions_only() -> bool | None:
    """Whether the loaded checkpoint answers /v1/systemone only, or None if unknown.

    Mirrors the check SGLang's tokenizer manager makes before refusing every
    other route (_validate_joint_schema_request): a joint schema head (Clef) or a
    pointer head (Kev) on the model config.
    """
    try:
        from sglang.srt.entrypoints.http_server import get_global_state

        model_config = get_global_state().tokenizer_manager.model_config
    except Exception:
        # Not loaded yet, or the SGLang internals moved.
        return None
    return (
        getattr(model_config, "joint_head_config", None) is not None
        or getattr(model_config, "pointer_head", None) is not None
    )


async def _send_error(send, status: int, message: str) -> None:
    body = json.dumps(
        {
            "object": "error",
            "message": message,
            "type": "BadRequestError",
            "param": None,
            "code": status,
        }
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


# TODO: SGLang v1.0.0 (sgl-project/sglang#47538) makes its own /invocations dispatch
# by body key: messages -> chat, prompt -> completions, input -> embeddings, and 400
# for any other body. It has no System One case, so this middleware and its
# decision-checkpoint default stay. When the image moves past it, update step 4 of
# the module docstring and docs/sglang/deployment/sagemaker.md, add the endpoint
# cases noted in test/sglang/sagemaker/test_sm_chat_endpoint.py, and keep the plain
# call in test/sglang/sagemaker/amzn2023/test_sm_clef_endpoint.py passing.
class SageMakerRouteMiddleware:
    """ASGI middleware that rewrites POST /invocations to an allowed SGLang route."""

    def __init__(self, app, default_route=None, decisions_only=serves_decisions_only):
        self.app = app
        self.default_route = default_route
        # Called until it gives an answer, which is then kept.
        self._decisions_only = decisions_only
        self._decision_default = None

    def _fallback_route(self) -> str | None:
        if self.default_route:
            return self.default_route
        if self._decision_default is None:
            answer = self._decisions_only()
            if answer is None:
                return None
            self._decision_default = DECISION_ROUTE if answer else ""
            if answer:
                logger.info(
                    "Decision checkpoint detected: /invocations defaults to %s",
                    DECISION_ROUTE,
                )
        return self._decision_default or None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["path"] != INVOCATIONS_PATH:
            await self.app(scope, receive, send)
            return

        route = parse_route(scope.get("headers", []))
        if route is not None and route not in ALLOWED_ROUTES:
            await _send_error(
                send,
                400,
                f"CustomAttributes route={route!r} is not allowed; use one of: "
                f"{', '.join(sorted(ALLOWED_ROUTES))}",
            )
            return
        route = route or self._fallback_route()
        if route:
            logger.debug("Rerouting %s -> %s", INVOCATIONS_PATH, route)
            scope = dict(scope)
            scope["path"] = route
            scope["raw_path"] = route.encode()
        await self.app(scope, receive, send)


def install(app, default_route=None):
    """Add SageMakerRouteMiddleware to a FastAPI/Starlette app once."""
    if getattr(app.state, _INSTALLED_FLAG, False):
        return app
    app.add_middleware(SageMakerRouteMiddleware, default_route=default_route)
    setattr(app.state, _INSTALLED_FLAG, True)
    return app


def __getattr__(name):
    # `sagemaker_serve:app` for SGLang's multi-tokenizer HTTP workers, which import
    # the app by path. Resolved lazily so importing this module needs no SGLang.
    if name == "app":
        from sglang.srt.entrypoints.http_server import app

        return install(app, default_route=configured_default_route())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    try:
        default_route = configured_default_route()
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    from sglang.srt.entrypoints.http_server import app

    install(app, default_route=default_route)
    # A user-set app path is kept, at the cost of routing in multi-tokenizer mode.
    os.environ.setdefault(_APP_PATH_ENV, _APP_PATH)
    fallback = default_route or "/v1/systemone for decision checkpoints, else chat completions"
    print(
        f"SageMaker /invocations routing: CustomAttributes route=<path>, else {fallback}",
        flush=True,
    )
    # Run SGLang's own `python -m sglang.launch_server` main, argv included.
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
