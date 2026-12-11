"""Check the two in-cluster APIs with one running replica each."""
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def call(service, path, payload=None, expected=200):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(f"http://{service}-service:8000/{path}", data=body,
                  headers={"Content-Type": "application/json"})
    try:
        response = urlopen(req, timeout=30)
    except HTTPError as exc:
        response = exc
    with response:
        assert response.status == expected, (path, response.status, response.read())
        assert response.headers["X-Pod-Name"]
        return json.load(response)


def main():
    for svc in ("classifier", "lm"):
        deadline = time.monotonic() + 30
        while True:
            try:
                assert call(svc, "healthz")["status"] == "ok"
                break
            except URLError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    errors = call("classifier", "metrics-simple")["total_errors"]
    for features in ([0] * 783, [float("inf")] + [0] * 783):
        call("classifier", "predict", {"features": features}, 422)
    assert call("classifier", "metrics-simple")["total_errors"] == errors + 2
    result = call("classifier", "predict", {"features": [0] * 784})
    assert len(result["probabilities"]) == 10 and 0 <= result["label"] <= 9

    errors = call("lm", "metrics-simple")["total_errors"]
    call("lm", "generate", {"prompt": " ", "max_new_tokens": 1}, 400)
    call("lm", "generate", {"prompt": "The weather today", "max_new_tokens": 0}, 422)
    limit = call("lm", "healthz")["max_total_tokens"]
    call("lm", "generate", {"prompt": " hello" * limit}, 422)
    assert call("lm", "metrics-simple")["total_errors"] == errors + 3
    prompt = " hello" * (limit - 1)
    assert call("lm", "generate", {"prompt": prompt, "max_new_tokens": 2})["generated_text"].startswith(prompt)
    print("Both services passed inference, boundary, pod identity and error counter checks.")


if __name__ == "__main__":
    main()
