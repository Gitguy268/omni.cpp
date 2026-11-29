# Security

omni reads model files, which are untrusted input, and `omni serve` runs a local HTTP server.
The most likely problems are a malformed model file crashing a parser, or a way around the
server's localhost-only checks.

What the server does: it binds to 127.0.0.1 unless started with `--allow-remote`, refuses requests
whose Host is not localhost, refuses cross-origin requests, and loads models only from the folder
given with `--models`.

## Reporting

Please report vulnerabilities privately through [GitHub private vulnerability reporting](https://github.com/Gitguy268/omni.cpp/security/advisories/new), not in a public issue. I aim to reply within a week.

Problems inside llama.cpp, stable-diffusion.cpp or whisper.cpp are best reported to those projects as well.

## Supported versions

Only the latest commit on `main` is supported until a release is published.
