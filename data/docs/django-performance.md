# Django Performance Handbook

## Avoiding N+1 queries

An N+1 query happens when code loads a list of objects and then runs one extra query per object to fetch a related record. In Django, use `select_related()` for foreign key and one-to-one relations; it performs a SQL JOIN and loads the related rows in a single query. Use `prefetch_related()` for many-to-many and reverse foreign key relations; it runs a second query and joins the results in Python.

Example: `Order.objects.select_related("customer").prefetch_related("items")` loads orders, their customers and their line items in three queries total, regardless of how many orders exist. Use django-debug-toolbar or `assertNumQueries` in tests to catch regressions.

## Transactions and row locking

Wrap multi-step writes in `transaction.atomic()` so they either all succeed or all roll back. When two requests may modify the same row, such as decrementing stock, use `select_for_update()` inside an atomic block. It locks the selected rows until the transaction ends, preventing lost updates. Keep the locked section short, and always lock rows in a consistent order to avoid deadlocks.

For simple counters prefer an `F()` expression, for example `Product.objects.filter(pk=1).update(stock=F("stock") - 1)`, which performs the arithmetic atomically in the database.

## Indexing

Add `db_index=True` or a `Meta.indexes` entry for columns used in frequent filters, joins and ordering. Composite indexes follow the leftmost-prefix rule: an index on `(status, created_at)` helps queries filtering on `status` or on both columns, but not on `created_at` alone. Use `EXPLAIN ANALYZE` in PostgreSQL to confirm that an index is actually used.

## Pagination at scale

`OFFSET` pagination gets slower as the offset grows because the database must skip rows. For large tables use keyset (cursor) pagination, which filters on the last seen value of an indexed column. Django REST Framework provides `CursorPagination` for this.
