"""Typed API errors: every failure is ``{"error": {"code", "message", "details"}}``."""

from __future__ import annotations

from typing import Any


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def not_found(kind: str, ident: Any) -> ApiError:
    return ApiError(404, f"{kind}_not_found", f"{kind} {ident!r} not found")


def invalid_transition(action: str, state: str, allowed: list[str]) -> ApiError:
    return ApiError(
        409, "invalid_state_transition",
        f"cannot {action} a world in state {state!r}",
        {"action": action, "state": state, "allowed_from": allowed},
    )


def unprocessable(code: str, message: str, details: Any = None) -> ApiError:
    return ApiError(422, code, message, details)


def conflict(code: str, message: str, details: Any = None) -> ApiError:
    return ApiError(409, code, message, details)
