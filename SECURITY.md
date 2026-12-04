# Security

Aegis Shield runs on your own computer and binds to 127.0.0.1. The realistic risks are a malicious web page talking to the local server, a malicious media file, and a malicious page the browser extension is used on.

Protections in place: Host and Origin allow-lists on every route and the live WebSocket, security headers, a strict Content-Security-Policy on the UI, bounded in-memory evidence storage, upload size limits, and model downloads checked against pinned SHA-256 hashes.

Known limits: there is no per-session access token yet, uploads are limited by size and extension but not yet by decoded content, and there is no rate limiting. Do not expose the server beyond localhost.

To report a vulnerability, open a private security advisory on the repository, or contact the maintainers directly. Please do not file public issues for security problems.
