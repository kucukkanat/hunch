# Errors and warnings

## Errors

Thrown as `HunchError` (TypeScript), returned as `HunchError` (Rust), sent as `{"error": {"code", "message"}}` with status 400 or 501 (HTTP).

| code | when |
|---|---|
| `INVALID_REQUEST` | malformed request, empty `questions`, unknown pinned `task` |
| `INVALID_CRITERIA` | a question's criteria do not fit its type |
| `INVALID_JSON` | a JSON body or row does not parse |
| `ZERO_SHOT_FALLBACK` | `strict: true` and a question is not part of a trained task |
| `NOT_IMPLEMENTED` | image assets, `box` questions, training methods other than `head` |
| `NETWORK_DISABLED` | a teacher points at a non-localhost URL without `allowNetwork` |
| `TEACHER_ERROR` | a teacher request failed or returned something unusable |
| `BUNDLE_ERROR` | a file is not a valid `.hunch` bundle |
| `TRAINING_ERROR` | nothing to train on, or no label matched a question |
| `IO_ERROR` | a model file is missing or unreadable |

## Warnings

Returned in `response.warnings` (and `extra.warnings` on typed results). The call still succeeds.

| code | meaning |
|---|---|
| `ZERO_SHOT_FALLBACK` | the bundle has trained tasks, but this question matches none of them, so it was answered zero-shot |
| `NO_SPAN_HEAD` | a zero-shot `spans` question on a tier without a generic span head; the answer is an empty list |
| `TRUNCATED` | the state exceeded the 512-token window |
