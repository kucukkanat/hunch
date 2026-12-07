# Errors and warnings

Errors carry a stable `code`: `HunchError.code` in TypeScript, `HunchError::code()` in Rust, `error.code` over HTTP.

| code | when |
|---|---|
| `INVALID_REQUEST` | malformed request: no questions, unknown task, input too long, empty tools |
| `INVALID_CRITERIA` | a question's criteria do not fit its type |
| `INVALID_JSON` | a request or file is not valid JSON |
| `ZERO_SHOT_FALLBACK` | `strict: true` and a question is not part of the trained task |
| `NOT_IMPLEMENTED` | image assets (Hunch is text-only), or embeddings from a bundle without the probe head |
| `BUNDLE_ERROR` | not a Hunch bundle, or a corrupt one |
| `TRAINING_ERROR` | too few usable rows, or decoding did not finish |
| `IO_ERROR` | a file could not be read or written |
| `NETWORK_DISABLED` | a teacher points at a non-localhost URL without opting in |
| `TEACHER_ERROR` | the teacher returned an error or unusable output |
| `BUSY` | (browser) another call is running while the model trains |

Warnings appear in `warnings` on decision responses and do not fail the call:

| code | meaning |
|---|---|
| `ZERO_SHOT_FALLBACK` | the question is not part of the model's trained task; it was answered by the adapted model anyway |
