# API Rate Limits

The REST API allows 600 requests per minute per workspace on standard plans and 3000 requests per minute on Enterprise plans. Every response includes X-RateLimit-Limit and X-RateLimit-Remaining headers so clients can pace themselves.

When you exceed the rate limit the API returns HTTP 429 with a Retry-After header. Clients should wait for the Retry-After interval and then retry with exponential backoff and jitter instead of retrying immediately.

API keys are created under Settings, then Developers, then API Keys. Rotate keys at least every 90 days, and revoke a key immediately if it may have leaked. Webhook endpoints must respond with a 2xx status within 10 seconds or the delivery is retried.
