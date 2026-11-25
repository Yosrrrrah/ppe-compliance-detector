"""Call the running PPE API with an in-memory sample image."""

import argparse
import json
import time
from io import BytesIO

import cv2
import numpy as np
import urllib.error
import urllib.parse
import urllib.request


def main() -> None:
    """Generate a JPEG, call the API, and print response JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    image = np.full((640, 640, 3), 128, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("Could not generate a smoke-test JPEG")
    buffer = BytesIO(encoded.tobytes())
    query = urllib.parse.urlencode({"conf": args.conf, "iou": args.iou})
    boundary = "ppe-smoke-boundary"
    body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="smoke.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode()
        + buffer.read()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    request = urllib.request.Request(
        f"{args.url.rstrip('/')}/predict?{query}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            status = response.status
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        status = error.code
        response_body = error.read().decode("utf-8")
    elapsed = (time.perf_counter() - started) * 1000.0
    print(f"HTTP {status}")
    print(f"client_latency_ms={elapsed:.3f}")
    try:
        print(json.dumps(json.loads(response_body), indent=2))
    except json.JSONDecodeError:
        print(response_body)


if __name__ == "__main__":
    main()
