# FastAPI Guide

## Dependency injection

FastAPI's dependency injection lets you declare reusable pieces of logic as functions and receive their results as parameters using `Depends()`. Typical dependencies are database sessions, the current authenticated user, and pagination parameters. FastAPI resolves the dependency graph per request, caches a dependency's result within the same request, and supports `yield` dependencies for setup and teardown, such as opening and closing a database session.

Dependencies can be overridden in tests with `app.dependency_overrides`, which makes it easy to swap a real database for a fake one.

## Validation with Pydantic

Request bodies are declared as Pydantic models. FastAPI validates types and constraints automatically and returns a 422 response with a detailed error list when validation fails. Use `Field(min_length=..., ge=..., le=...)` for constraints, and separate input and output models so internal fields such as password hashes are never exposed.

## Async vs sync endpoints

Declare an endpoint with `async def` only when everything it awaits is non-blocking. Plain `def` endpoints run in a thread pool, so blocking calls such as a synchronous database driver or the `requests` library are safe there. Calling blocking code inside `async def` freezes the event loop and hurts the throughput of every other request.

## Streaming responses

`StreamingResponse` sends data as it is produced. With the media type `text/event-stream` it implements Server-Sent Events, which is the simplest way to stream LLM tokens to a browser because it works over plain HTTP and the browser handles reconnection.

## Background tasks

Use `BackgroundTasks` for small jobs that can run after the response is sent, such as sending an email. For long-running or retried work use a task queue such as Celery or RQ.
