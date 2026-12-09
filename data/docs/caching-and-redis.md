# Caching and Redis

## Cache-aside pattern

In the cache-aside pattern the application first looks for a value in Redis. On a hit it returns the cached value. On a miss it reads from the database, writes the result to Redis with a time-to-live (TTL), and returns it. This is the most common strategy because the cache only holds data that was actually requested.

## Cache invalidation strategies

Invalidation is the hard part of caching. Three practical approaches:

1. **TTL expiry**: every key expires after a fixed time. Simple and safe when slightly stale data is acceptable. Add random jitter to TTLs so many keys do not expire at the same moment.
2. **Explicit invalidation**: delete or update the key whenever the underlying row changes, for example in a Django `post_save` signal or in the service layer. Delete after the database transaction commits, using `transaction.on_commit`, to avoid caching uncommitted data.
3. **Versioned keys**: include a version number in the key, such as `user:42:v7`, and bump the version on change. Old entries simply age out.

## Cache stampede

When a popular key expires, many requests can hit the database at once. Mitigate this with a short lock so only one request rebuilds the value, with stale-while-revalidate behaviour, or with jittered TTLs.

## Rate limiting with Redis

A fixed-window rate limiter increments a key such as `rate:{ip}:{minute}` using `INCR` and sets an expiry on first use. A sliding window uses a sorted set of timestamps. Both are atomic and fast, and they work across multiple application servers.

## Queues

Redis lists and streams can back lightweight job queues. Celery and RQ both use Redis as a broker. Make tasks idempotent because a task may be delivered more than once.
