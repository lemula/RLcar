"""Encoding and decoding for the truck-control STM32 newline protocol."""

from __future__ import annotations

import json
import math


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def encode_control_frame(
    steering_rad: float,
    throttle: float,
    max_steering_deg: float = 30.0,
) -> bytes:
    """Encode signed throttle while retaining the required brake JSON key."""
    values = (steering_rad, throttle, max_steering_deg)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("control frame contains a non-finite value")

    steering_deg = clamp(
        math.degrees(steering_rad),
        -abs(max_steering_deg),
        abs(max_steering_deg),
    )
    throttle = clamp(throttle, -1.0, 1.0)

    payload = {
        "type": "truck_control",
        "steering": round(steering_deg, 3),
        "throttle": round(throttle, 4),
        # The current STM32 JSON parser still requires this compatibility
        # field. Longitudinal actuation is carried entirely by signed throttle.
        "brake": 0.0,
    }
    return (
        json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("ascii")


def decode_status_line(line: bytes | str) -> dict | None:
    if isinstance(line, bytes):
        text = line.decode("ascii", errors="strict")
    else:
        text = line
    payload = json.loads(text.strip())
    if not isinstance(payload, dict) or payload.get("type") != "truck":
        return None
    return payload


def extract_steering_feedback_deg(payload: dict) -> float | None:
    """Return valid physical steering feedback in degrees."""
    valid = payload.get("feedback_valid")
    if valid not in (True, 1, 1.0):
        return None

    # New firmware names the ADC value sensor_steering_deg. Keep the older
    # current_steering_deg field as a compatibility fallback.
    for key in ("sensor_steering_deg", "current_steering_deg"):
        value = payload.get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            return float(value)
    return None
