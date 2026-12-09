# Cloud storage setup

The cloud deployment uses Supabase PostgreSQL, a TLS-enabled Redis endpoint,
and Cloudflare R2. Start from the placeholder-only [`.env.cloud.example`](../.env.cloud.example);
copy values into the platform's secret manager instead of committing a
populated environment file.

## PostgreSQL

- Set `DATABASE_URL` to the Supavisor transaction-pooler URL and enable
  `DATABASE_POOLED_ENDPOINT=true`.
- Keep TLS settings out of the connection URL. Set
  `DATABASE_SSL_MODE=verify-full`; this validates both the server certificate
  and hostname. The weaker `require` mode is rejected.
- Set `MIGRATION_DATABASE_URL` separately to the direct Supabase endpoint and
  migration/owner role. Apply schema migrations and grants only in an
  explicitly approved deployment operation; application startup does not
  migrate the database.
- Review the role grants and RLS/exposed-schema policy in Supabase before
  enabling persistence. Application credentials should not be owner-level.

## Redis

Set `REDIS_URL` to the managed provider's `rediss://` endpoint. Cache and rate
limiting use one shared client with bounded connections and short socket
timeouts. Redis unavailability is visible in `/health`; in-process fallback
is not a substitute for shared state across multiple replicas.

## Cloudflare R2

The application upload store uses the S3-compatible `S3_*` settings; the
separate `R2_*` configuration is reserved for curated datasets and explicitly
managed artifacts. Use HTTPS endpoints, bucket-scoped credentials, and
different buckets or tokens when access separation is required. Do not mix
user-upload keys with dataset/model artifact prefixes.

The health endpoint performs read-only bucket checks. Dataset uploads,
model downloads, object deletion, and R2 integration tests that create objects
must be approved separately. Model inference currently expects verified local
checkpoint files; do not enable unreviewed remote checkpoint downloads.

## Connection validation

After supplying real credentials through the secret manager, call `/health`
and verify that `dependencies.postgresql`, `dependencies.redis`, and
`dependencies.object_storage` report `connected` (and
`dependencies.dataset_storage` when R2 is enabled). The endpoint reports only
dependency states; it never includes connection strings or provider error
details. A `degraded` response means at least one configured dependency is
unavailable. The checks are read-only and do not create or modify objects or
database schema.
