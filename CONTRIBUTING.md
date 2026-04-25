# Contributing to PenProject

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow
- No harassment, discrimination, or toxic behavior

## How to Contribute

### Reporting Bugs

1. Check existing issues first
2. Use the bug report template
3. Include:
   - Python version
   - OS and environment
   - Steps to reproduce
   - Expected vs actual behavior
   - Relevant logs from `logs/`

### Suggesting Features

1. Open an issue with the feature request template
2. Explain the use case and motivation
3. Provide examples if possible
4. Be open to discussion and alternatives

### Pull Requests

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/your-feature-name`
3. **Make your changes**:
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation
   - Keep commits atomic and well-described
4. **Run tests**: `python3 -m pytest -v`
5. **Update CHANGELOG.md** (if applicable)
6. **Submit PR** with clear description

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/PenProject.git
cd PenProject

# Install dependencies
pip install -r requirements.txt --break-system-packages

# Run tests
python3 -m pytest test_bugfixes.py agents/test_agents.py -v

# Run in mock mode (no Ollama needed)
python main.py
```

## Code Style

- **Python 3.12+** required
- Use **type hints** for all function signatures
- Follow **PEP 8** style guide
- Use **pathlib.Path** for file operations
- Prefer **Pydantic models** for data structures
- Write **docstrings** for public APIs

### Example

```python
from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field

def process_file(path: Path, max_size: int = 1024) -> dict[str, Any]:
    """
    Process a file and return metadata.
    
    Args:
        path: Path to the file
        max_size: Maximum file size in bytes
        
    Returns:
        Dictionary with file metadata
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file exceeds max_size
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    # ... implementation
```

## Testing

- All new features must include tests
- Aim for >80% code coverage
- Use mock mode for tests (no external dependencies)
- Test both success and failure cases

```bash
# Run all tests
python3 -m pytest -v

# Run specific test file
python3 -m pytest test_bugfixes.py -v

# Run with coverage
python3 -m pytest --cov=. --cov-report=html
```

## Documentation

- Update README.md for user-facing changes
- Update docs/ for architectural changes
- Add docstrings for new functions/classes
- Include examples in docstrings

## Commit Messages

Use clear, descriptive commit messages:

```
feat: add verifier confidence scoring
fix: resolve step_id uniqueness issue
docs: update RAG pipeline documentation
test: add executor retry logic tests
refactor: simplify planner JSON parsing
```

Prefixes:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `test`: Adding or updating tests
- `refactor`: Code restructuring
- `perf`: Performance improvement
- `chore`: Maintenance tasks

## Project Structure

```
PenProject/
├── agents/          — Agent implementations
├── api/             — FastAPI endpoints
├── evaluation/      — Metrics and benchmarks
├── models/          — LLM adapter
├── mocks/           — Mock implementations
├── rag/             — RAG pipeline
├── ui/              — Gradio interface
├── config.py        — Configuration loader
├── logger.py        — Logging setup
└── main.py          — Entry point
```

## Review Process

1. Maintainers will review your PR within 3-5 days
2. Address feedback and update your PR
3. Once approved, maintainers will merge
4. Your contribution will be credited in CHANGELOG.md

## Questions?

- Open a discussion on GitHub
- Check existing issues and documentation
- Be patient and respectful

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
