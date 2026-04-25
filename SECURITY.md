# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.2.x   | :white_check_mark: |
| < 0.2   | :x:                |

## Security Features

This project implements multiple security layers:

### 1. Safety Gate
- Pre-execution filtering of potentially harmful requests
- Keyword-based detection with word boundary matching
- Three-tier decision system (ALLOWED/WARNED/DENIED)
- Educational framing for borderline requests

### 2. Input Validation
- Pydantic models for all data structures
- Type checking and bounds validation
- YAML safe loading (no arbitrary code execution)
- No use of `eval()`, `exec()`, or `pickle`

### 3. Model Adapter Security
- Timeout protection (60s default)
- Connection error handling
- Response validation
- No credential storage in code

### 4. File System Safety
- All paths use `pathlib.Path` (no shell injection)
- Relative path resolution from project root
- No arbitrary file access outside project directory
- JSON-only serialization (no pickle)

## Known Limitations

1. **Safety Gate is model-dependent** — relies on LLM judgment; for production, add rule-based backup
2. **No output audit** — responses are logged but not post-processed for safety
3. **FAISS in-memory** — index lives in RAM; no encryption at rest
4. **No rate limiting** — API endpoints lack request throttling
5. **No authentication** — API runs on localhost without auth (intended for local use)

## Reporting a Vulnerability

If you discover a security vulnerability, please:

1. **DO NOT** open a public issue
2. Email the maintainers directly (see CONTRIBUTING.md for contact)
3. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

We will respond within 48 hours and work with you to address the issue.

## Security Best Practices for Users

1. **Run in isolated environment** — use virtual machines or containers for testing
2. **Review generated plans** — always inspect agent plans before execution
3. **Limit network access** — run on localhost, use firewall rules
4. **Keep dependencies updated** — regularly update Python packages
5. **Use mock mode for demos** — avoid exposing real LLM endpoints
6. **Audit logs regularly** — check `logs/` for suspicious activity

## Dependency Security

We use:
- `yaml.safe_load()` (not `yaml.load()`)
- `requests` with timeout
- Pydantic for validation
- No deprecated or unmaintained packages

Run security audits:
```bash
pip install safety
safety check -r requirements.txt
```

## Disclosure Timeline

- **Day 0**: Vulnerability reported
- **Day 1-2**: Initial response and triage
- **Day 3-7**: Fix development and testing
- **Day 8-14**: Coordinated disclosure and patch release
- **Day 15+**: Public disclosure (if appropriate)
