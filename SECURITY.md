# Security Policy — Negareh (نگاره)

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `main` (latest release) | :white_check_mark: |
| Older commits | :x: |

## Security Practices

- **100% Local Offline Audio Processing:** Voice recordings never leave the user's machine; no third-party cloud speech APIs are contacted.
- **Safe Media Handling:** Validate untrusted audio inputs before decoding via FFmpeg/torchaudio and avoid loading unverified pickle checkpoints.

## Reporting a Vulnerability

Please **do not** open a public GitHub Issue for security vulnerabilities or leaked credentials.

Instead, report responsibly via email to **seyedjalili.ai@gmail.com** with:
1. Repository name (`arshiaseyedjalili/Negareh`) and affected file/version.
2. Clear reproduction steps or proof-of-concept.
3. Suggested mitigation (if available).

We acknowledge reports within **48 hours** and coordinate a verified patch before public disclosure.
