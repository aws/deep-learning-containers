"""A strands-decider model served by the image answers the SageMaker contract on GPU.

The workflow starts the container as SageMaker does (`docker run IMAGE serve`, the model at /opt/ml/model) and
waits for /ping; these tests only call the server. ENDPOINT_URL is the server, EXPECTED_MODEL the checkpoint
folder served.
"""

import json
import os
import time
import urllib.error
import urllib.request

import pytest

ENDPOINT_URL = os.environ.get("ENDPOINT_URL", "http://localhost:8080")
EXPECTED_MODEL = os.environ["EXPECTED_MODEL"]

URGENT = "Help! My payouts have been failing for 3 days and nobody answers my emails!"
CALM = "Thanks, the order arrived on time and everything works as described."
DEPARTMENT = {
    "type": "choice",
    "instructions": "Route it.",
    "criteria": {"billing": "money, payouts, invoices", "technical": "bugs", "sales": "pricing"},
}
FRUSTRATION = {
    "type": "score",
    "instructions": "How frustrated is the customer?",
    "criteria": ["Calm", "Frustrated", "Very angry"],
}


def _post(path: str, body: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{ENDPOINT_URL}{path}", json.dumps(body).encode(), {"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def _ask(state: str, questions: dict) -> dict:
    status, body = _post("/invocations", {"state": state, "questions": questions})
    assert status == 200, body
    return body


def _noul(state: str) -> float:
    return _ask(state, {"q": {"type": "noul", "instructions": "Does this convey urgency?"}})[
        "answers"
    ]["q"]["noul"]


# First, while no other test has run: the warm-up at start must leave nothing for the first caller to compile.
# Without it, the first request on the Qwen3.5 models takes about 37 s (14 s for 3 questions). Warm, every
# request here takes 0.1 to 0.5 s on every model and GPU this runs on, so 3 s is a wide margin, not a latency
# target.
@pytest.mark.parametrize("n_questions", [1, 3, 17, 32])
def test_the_first_requests_after_ping_are_warm(n_questions):
    questions = {
        f"q{i}": {"type": "noul", "instructions": f"Is point {i} about money?"}
        for i in range(n_questions)
    }
    started = time.perf_counter()
    answers = _ask(f"A first request with {n_questions} questions.", questions)["answers"]
    elapsed = time.perf_counter() - started
    assert len(answers) == n_questions
    assert elapsed < 3, (
        f"{elapsed:.1f} s: a compile reached the request (warm-up missing or incomplete)"
    )


def test_ping_reports_the_served_model_on_cuda():
    with urllib.request.urlopen(f"{ENDPOINT_URL}/ping", timeout=30) as response:
        health = json.load(response)
    assert health["status"] == "ok"
    assert health["model"] == EXPECTED_MODEL
    assert health["device"].startswith("cuda")


def _health() -> dict:
    with urllib.request.urlopen(f"{ENDPOINT_URL}/ping", timeout=10) as response:
        return json.load(response)


def _png(rgb: tuple[int, int, int], size: int = 64) -> str:
    """A plain RGB square as a base64 PNG, written without an imaging library."""
    import base64
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    row = b"\x00" + bytes(rgb) * size
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * size))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def _is_v2() -> bool:
    # v2 model checkpoints report their decision_config.json interface in /ping; v1 has no such field.
    return _health().get("interface") == "strands-decider"


def test_a_model_that_takes_images_answers_with_one():
    # The v2 Gemma 4 checkpoints in the matrix (E2B, E4B, 12B, 26B-A4B, 31B) all list image input in their
    # decision_config.json; serving it needs the image's Pillow and torchvision, so one that reports no image
    # input is a broken image. v1 checkpoints are served text only.
    if not _is_v2():
        pytest.skip("a v1 checkpoint, served text only")
    assert _health().get("images") is True, "this v2 Gemma 4 checkpoint should take images"
    status, body = _post(
        "/invocations",
        {
            "state": "A photo the customer attached to the return request.",
            "images": [_png((200, 30, 30))],
            "questions": {"q": {"type": "noul", "instructions": "Is the photo mostly red?"}},
        },
    )
    assert status == 200, body
    assert 0.0 <= body["answers"]["q"]["noul"] <= 1.0


def test_each_question_type_returns_a_distribution():
    answers = _ask(
        URGENT,
        {
            "is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
            "department": DEPARTMENT,
            "frustration": FRUSTRATION,
        },
    )["answers"]

    assert 0.0 <= answers["is_urgent"]["noul"] <= 1.0

    department = answers["department"]
    assert department["choice"] in DEPARTMENT["criteria"]
    assert set(department["probabilities"]) == set(DEPARTMENT["criteria"])
    assert sum(department["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert department["choice"] == max(
        department["probabilities"], key=department["probabilities"].get
    )

    frustration = answers["frustration"]
    assert 0.0 <= frustration["score"] <= len(FRUSTRATION["criteria"]) - 1
    assert sum(frustration["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_the_model_tells_urgent_from_calm():
    # Far apart on every published model (an urgent payout failure reads 0.86 to 0.98), so the weights, the
    # adapter and the head all loaded: a model with random or missing weights can't separate them.
    assert _noul(URGENT) > 0.6
    assert _noul(CALM) < 0.4


def test_the_payout_failure_routes_to_billing_or_technical():
    answer = _ask(URGENT, {"department": DEPARTMENT})["answers"]["department"]
    assert answer["choice"] in ("billing", "technical")
    assert answer["probabilities"]["sales"] < 0.2


def test_invocations_and_v1_systemone_give_the_same_answers():
    body = {"state": URGENT, "questions": {"department": DEPARTMENT, "frustration": FRUSTRATION}}
    sagemaker_status, sagemaker = _post("/invocations", body)
    api_status, api = _post("/v1/systemone", body)
    assert (sagemaker_status, api_status) == (200, 200), (sagemaker, api)
    for name, answer in sagemaker["answers"].items():
        for option, p in answer["probabilities"].items():
            assert api["answers"][name]["probabilities"][option] == pytest.approx(p, abs=1e-3)


def test_one_question_answers_alone_as_among_others():
    # Several questions share one encoding of the state (the prefix cache); the answer must not depend on it.
    alone = _ask(URGENT, {"department": DEPARTMENT})["answers"]["department"]["probabilities"]
    together = _ask(URGENT, {"department": DEPARTMENT, "frustration": FRUSTRATION})["answers"][
        "department"
    ]
    for option, p in alone.items():
        assert together["probabilities"][option] == pytest.approx(p, abs=0.02)


def test_more_questions_than_one_batch_are_all_answered():
    # Above --max-batch (32) the engine runs the questions in chunks.
    questions = {
        f"q{i}": {"type": "noul", "instructions": f"Is point {i} about money?"} for i in range(40)
    }
    assert len(_ask(URGENT, questions)["answers"]) == 40


def test_a_malformed_question_is_rejected():
    status, _ = _post("/invocations", {"state": URGENT, "questions": {"q": {"type": "choice"}}})
    assert status == 422


def test_ping_answers_within_two_seconds_under_load():
    """SageMaker gives a health check 2 s and real-time endpoints don't cap concurrent requests: with more
    requests in flight than the server has worker threads (40), /ping must still answer in time.

    The requests are small (one question), so they fill the thread pool without exhausting GPU memory;
    each caller sends them back to back so the pool stays full however fast they are."""
    import threading

    body = {
        "state": URGENT,
        "questions": {"q": {"type": "noul", "instructions": "Does this convey urgency?"}},
    }
    done = threading.Event()
    lock = threading.Lock()
    in_flight = 0
    statuses = []

    def invoke_until_done():
        nonlocal in_flight
        while not done.is_set():
            with lock:
                in_flight += 1
            status = _post("/invocations", body)[0]
            with lock:
                in_flight -= 1
                statuses.append(status)

    callers = [threading.Thread(target=invoke_until_done) for _ in range(48)]
    for t in callers:
        t.start()
    try:
        deadline = time.monotonic() + 10
        while in_flight <= 40:
            assert time.monotonic() < deadline, (
                f"only {in_flight} requests in flight: the pool never filled"
            )
            time.sleep(0.05)
        started = time.perf_counter()
        with urllib.request.urlopen(f"{ENDPOINT_URL}/ping", timeout=2) as response:
            assert response.status == 200
        elapsed = time.perf_counter() - started
    finally:
        done.set()
        for t in callers:
            t.join(timeout=120)

    assert elapsed < 2
    assert statuses and set(statuses) == {200}


def test_a_burst_of_large_requests_all_succeed():
    """Real-time endpoints don't cap concurrent requests. Without --max-concurrency, 64 of these at once ran
    every request on the GPU together and all of them failed (out of GPU memory, HTTP 500); with the image's
    default (DECIDER_MAX_CONCURRENCY=1) they queue. v1 answers every one. v2 waits at most --queue-timeout
    (the image's DECIDER_QUEUE_TIMEOUT, 45 s, inside a SageMaker invocation's 60 s) and then refuses as busy
    (503): a burst on a slower GPU sees some of those, never a failure."""
    from concurrent.futures import ThreadPoolExecutor

    body = {
        "state": URGENT * 80,
        "questions": {
            f"q{i}": {"type": "noul", "instructions": f"Is point {i} about money?"}
            for i in range(16)
        },
    }

    def invoke(_):
        request = urllib.request.Request(
            f"{ENDPOINT_URL}/invocations",
            json.dumps(body).encode(),
            {"content-type": "application/json"},
        )
        try:
            # Queued behind the whole burst, so allow far longer than one request takes.
            with urllib.request.urlopen(request, timeout=600) as response:
                return response.status, len(json.load(response)["answers"])
        except urllib.error.HTTPError as e:
            return e.code, 0

    with ThreadPoolExecutor(64) as pool:
        results = list(pool.map(invoke, range(64)))

    counts = {r: results.count(r) for r in set(results)}
    if _is_v2():
        assert set(results) <= {(200, 16), (503, 0)} and (200, 16) in counts, counts
    else:
        assert results == [(200, 16)] * 64, counts
    with urllib.request.urlopen(f"{ENDPOINT_URL}/ping", timeout=2) as response:
        assert response.status == 200
