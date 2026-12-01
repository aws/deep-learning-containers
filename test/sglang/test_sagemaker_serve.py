"""Unit tests for the SGLang SageMaker /invocations routing (sagemaker_serve.py).

CPU-only, no container and no SGLang install: the shipped
``scripts/docker/sglang/sagemaker_serve.py`` is loaded by path, requests go through
Starlette apps built here, and the few SGLang modules the launcher touches are
stand-ins registered in sys.modules.

The contract under test:

  * POST /invocations reaches the route named by the request's
    CustomAttributes ``route=<path>``, else SAGEMAKER_INVOCATIONS_ROUTE, else
    /v1/systemone for a decision checkpoint (Clef, Kev), else SGLang's own
    /invocations.
  * Only inference routes can be reached that way; admin routes are refused.
  * The launcher installs the routing on SGLang's app and runs
    ``python -m sglang.launch_server`` with the same argv.
"""

import asyncio
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

SERVE = Path(__file__).resolve().parents[2] / "scripts" / "docker" / "sglang" / "sagemaker_serve.py"


def _load_module():
    """Import the shipped module by path so the tests exercise the real file."""
    spec = importlib.util.spec_from_file_location("sagemaker_serve", SERVE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sagemaker_serve = _load_module()

# A sample of SGLang's admin routes, which share the port with inference.
ADMIN_ROUTES = [
    "/update_weights_from_disk",
    "/load_lora_adapter",
    "/release_memory_occupation",
    "/flush_cache",
    "/configure_logging",
    "/start_profile",
    "/abort_request",
    "/pause_generation",
    "/set_internal_state",
]


def _answers_as(path):
    async def answer(request):
        return JSONResponse({"served_by": path})

    return answer


def build_app(decisions_only=False, default_route=None):
    """A Starlette app with SGLang's route names; each answers with its own path."""
    routes = [
        Route(path, _answers_as(path), methods=["POST"])
        for path in ["/invocations", *sagemaker_serve.ALLOWED_ROUTES, *ADMIN_ROUTES]
    ]
    app = Starlette(routes=routes)
    app.add_middleware(
        sagemaker_serve.SageMakerRouteMiddleware,
        default_route=default_route,
        decisions_only=lambda: decisions_only,
    )
    return app


def post(app, path, custom_attributes=None):
    """POST to an ASGI app in-process. Returns (status, JSON body)."""
    headers = [(b"content-type", b"application/json")]
    if custom_attributes is not None:
        headers.append((b"x-amzn-sagemaker-custom-attributes", custom_attributes.encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8080),
    }
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        messages.append(message)

    asyncio.run(app(scope, receive, send))
    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return status, json.loads(body)


# --- routing -------------------------------------------------------------------


def test_invocations_reaches_the_route_named_in_custom_attributes():
    status, body = post(build_app(), "/invocations", "route=/v1/systemone")
    assert (status, body) == (200, {"served_by": "/v1/systemone"})


@pytest.mark.parametrize("route", sorted(sagemaker_serve.ALLOWED_ROUTES))
def test_every_allowed_route_is_reachable(route):
    status, body = post(build_app(), "/invocations", f"route={route}")
    assert (status, body) == (200, {"served_by": route})


def test_invocations_without_a_route_stays_on_sglang_invocations():
    status, body = post(build_app(), "/invocations")
    assert (status, body) == (200, {"served_by": "/invocations"})


def test_decision_checkpoint_defaults_invocations_to_systemone():
    status, body = post(build_app(decisions_only=True), "/invocations")
    assert (status, body) == (200, {"served_by": "/v1/systemone"})


def test_decision_checkpoint_still_honors_the_request_route():
    status, body = post(build_app(decisions_only=True), "/invocations", "route=/v1/score")
    assert (status, body) == (200, {"served_by": "/v1/score"})


def test_endpoint_default_route_applies_when_the_request_names_none():
    app = build_app(default_route="/v1/embeddings")
    assert post(app, "/invocations") == (200, {"served_by": "/v1/embeddings"})


def test_request_route_wins_over_endpoint_default():
    app = build_app(default_route="/v1/embeddings")
    assert post(app, "/invocations", "route=/v1/rerank") == (200, {"served_by": "/v1/rerank"})


def test_endpoint_default_wins_over_decision_checkpoint_default():
    app = build_app(decisions_only=True, default_route="/v1/decisions")
    assert post(app, "/invocations") == (200, {"served_by": "/v1/decisions"})


@pytest.mark.parametrize("route", ADMIN_ROUTES)
def test_admin_routes_are_not_reachable_through_invocations(route):
    status, body = post(build_app(), "/invocations", f"route={route}")
    assert status == 400
    assert route in body["message"]


def test_unknown_route_is_refused_not_sent_to_chat():
    status, body = post(build_app(), "/invocations", "route=/v1/nope")
    assert status == 400
    assert "/v1/nope" in body["message"]


def test_other_paths_are_never_rewritten():
    """Direct calls (EC2-style) go where they were sent, header or not."""
    app = build_app(decisions_only=True, default_route="/v1/embeddings")
    status, body = post(app, "/v1/chat/completions", "route=/flush_cache")
    assert (status, body) == (200, {"served_by": "/v1/chat/completions"})


def test_model_state_is_asked_until_known_then_cached():
    answers = iter([None, True])
    calls = []
    seen = []

    def decisions_only():
        calls.append(1)
        return next(answers)

    async def inner(scope, receive, send):
        seen.append(scope["path"])

    middleware = sagemaker_serve.SageMakerRouteMiddleware(inner, decisions_only=decisions_only)
    scope = {"type": "http", "path": "/invocations", "headers": []}
    for _ in range(3):
        asyncio.run(middleware(dict(scope), None, None))
    # Unknown (model not loaded) leaves /invocations alone; the first real answer sticks.
    assert seen == ["/invocations", "/v1/systemone", "/v1/systemone"]
    assert len(calls) == 2


def test_non_http_scopes_pass_through():
    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["path"])

    middleware = sagemaker_serve.SageMakerRouteMiddleware(inner, default_route="/v1/systemone")
    asyncio.run(
        middleware({"type": "websocket", "path": "/invocations", "headers": []}, None, None)
    )
    assert seen == ["/invocations"]


# --- CustomAttributes parsing ---------------------------------------------------


@pytest.mark.parametrize(
    ("value", "route"),
    [
        ("route=/v1/systemone", "/v1/systemone"),
        ("trace=abc,route=/v1/systemone,x=1", "/v1/systemone"),
        ("trace=abc; route=/v1/systemone", "/v1/systemone"),
        ("Route=/v1/systemone", "/v1/systemone"),
        ("route=v1/systemone", "/v1/systemone"),
        ("route= /v1/systemone ", "/v1/systemone"),
        ("route=", None),
        ("trace=abc", None),
        ("xroute=/flush_cache", None),
        ("c000b4f9-df62-4c85-a0bf-7c525f9104a4", None),
    ],
)
def test_parse_route(value, route):
    headers = [(b"X-Amzn-SageMaker-Custom-Attributes", value.encode())]
    assert sagemaker_serve.parse_route(headers) == route


def test_parse_route_without_the_header():
    assert sagemaker_serve.parse_route([(b"content-type", b"application/json")]) is None


# --- SAGEMAKER_INVOCATIONS_ROUTE -----------------------------------------------


def test_default_route_is_unset_by_default(monkeypatch):
    monkeypatch.delenv("SAGEMAKER_INVOCATIONS_ROUTE", raising=False)
    assert sagemaker_serve.configured_default_route() is None


def test_default_route_is_normalized(monkeypatch):
    monkeypatch.setenv("SAGEMAKER_INVOCATIONS_ROUTE", " v1/systemone ")
    assert sagemaker_serve.configured_default_route() == "/v1/systemone"


@pytest.mark.parametrize("route", ["/flush_cache", "/v1/nope"])
def test_default_route_must_be_allowed(monkeypatch, route):
    monkeypatch.setenv("SAGEMAKER_INVOCATIONS_ROUTE", route)
    with pytest.raises(ValueError, match="SAGEMAKER_INVOCATIONS_ROUTE"):
        sagemaker_serve.configured_default_route()


# --- launcher ---------------------------------------------------------------------


@pytest.fixture
def app_path_env(monkeypatch):
    """Start with SGLANG_HTTP_SERVER_APP_PATH unset and restore it afterwards.

    setenv first so monkeypatch records the original value; main() changes the
    variable with os.environ.setdefault, which monkeypatch does not track.
    """
    monkeypatch.setenv("SGLANG_HTTP_SERVER_APP_PATH", "unset")
    monkeypatch.delenv("SGLANG_HTTP_SERVER_APP_PATH")


@pytest.fixture
def fake_sglang(monkeypatch):
    """Stand-ins for the SGLang modules the launcher imports."""
    http_server = types.ModuleType("sglang.srt.entrypoints.http_server")
    http_server.app = Starlette()
    http_server.state = None
    http_server.get_global_state = lambda: http_server.state
    for name in ("sglang", "sglang.srt", "sglang.srt.entrypoints"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", http_server)
    return http_server


def test_launcher_installs_routing_then_runs_sglang_launch_server(
    fake_sglang, app_path_env, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        sagemaker_serve.runpy, "run_module", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setenv("SAGEMAKER_INVOCATIONS_ROUTE", "/v1/systemone")

    sagemaker_serve.main()

    assert calls == [(("sglang.launch_server",), {"run_name": "__main__", "alter_sys": True})]
    middleware = fake_sglang.app.user_middleware
    assert [m.cls for m in middleware] == [sagemaker_serve.SageMakerRouteMiddleware]
    assert middleware[0].kwargs["default_route"] == "/v1/systemone"
    # Multi-tokenizer HTTP workers import the app from here, so they get the routing too.
    assert os.environ["SGLANG_HTTP_SERVER_APP_PATH"] == "sagemaker_serve:app"


def test_launcher_keeps_a_user_set_app_path(fake_sglang, monkeypatch):
    monkeypatch.setattr(sagemaker_serve.runpy, "run_module", lambda *args, **kwargs: None)
    monkeypatch.setenv("SGLANG_HTTP_SERVER_APP_PATH", "my_app:app")
    sagemaker_serve.main()
    assert os.environ["SGLANG_HTTP_SERVER_APP_PATH"] == "my_app:app"


def test_launcher_refuses_a_disallowed_default_route(monkeypatch, capsys):
    """Fails before SGLang starts (no SGLang is importable here)."""
    monkeypatch.setenv("SAGEMAKER_INVOCATIONS_ROUTE", "/update_weights_from_disk")
    with pytest.raises(SystemExit) as exit_info:
        sagemaker_serve.main()
    assert exit_info.value.code == 1
    assert "SAGEMAKER_INVOCATIONS_ROUTE" in capsys.readouterr().err


def test_module_app_is_sglangs_app_with_routing_installed_once(fake_sglang, monkeypatch):
    monkeypatch.delenv("SAGEMAKER_INVOCATIONS_ROUTE", raising=False)
    assert sagemaker_serve.app is fake_sglang.app
    assert sagemaker_serve.app is fake_sglang.app
    assert len(fake_sglang.app.user_middleware) == 1


def test_unknown_module_attributes_still_raise():
    with pytest.raises(AttributeError):
        sagemaker_serve.not_a_thing


# --- decision checkpoint detection ---------------------------------------------


def _state(joint_head_config=None, pointer_head=None):
    model_config = types.SimpleNamespace(
        joint_head_config=joint_head_config, pointer_head=pointer_head
    )
    return types.SimpleNamespace(tokenizer_manager=types.SimpleNamespace(model_config=model_config))


def test_clef_joint_schema_head_serves_decisions_only(fake_sglang):
    fake_sglang.state = _state(joint_head_config={"num_layers": 2})
    assert sagemaker_serve.serves_decisions_only() is True


def test_kev_pointer_head_serves_decisions_only(fake_sglang):
    fake_sglang.state = _state(pointer_head={"layer": -1})
    assert sagemaker_serve.serves_decisions_only() is True


def test_generation_model_is_not_a_decision_checkpoint(fake_sglang):
    fake_sglang.state = _state()
    assert sagemaker_serve.serves_decisions_only() is False


def test_detection_is_unknown_before_the_model_loads(fake_sglang):
    assert sagemaker_serve.serves_decisions_only() is None
