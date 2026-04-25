"""
Quick Start Guide for AgentFlow
"""

# AgentFlow Quick Start

## Installation (5 minutes)

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/AgentFlow.git
cd AgentFlow

# Install dependencies
pip install -r requirements.txt

# Verify installation
python3 -m pytest test_bugfixes.py agents/test_agents.py -v
```

## First Run (Mock Mode - No LLM Required)

```bash
# Run a simple query
python main.py

# Run evaluation suite
python main.py eval
```

## With Ollama (Optional)

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Start Ollama
ollama serve

# Pull a model
ollama pull llama3

# Update config.yaml
# Change: runtime.mode: "live"

# Start API
python main.py start-api

# Or start web UI
python main.py start-ui
```

## Configuration

Edit `config.yaml`:

```yaml
runtime:
  mode: "mock"  # Change to "live" for Ollama

model:
  name: "llama3"
  temperature: 0.7

rag:
  enabled: true
  top_k: 3
```

## Next Steps

- Read [Architecture Overview](docs/architecture.md)
- Explore [Agent Design](docs/agent_architecture.md)
- Check [Safety Policy](docs/safety_policy.md)
- Run evaluation: `python main.py eval`

## Troubleshooting

**Tests fail?**
```bash
# Check Python version
python3 --version  # Should be 3.12+

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

**Ollama connection error?**
```bash
# Check Ollama is running
curl http://localhost:11434/api/tags

# Set custom URL
export OLLAMA_BASE_URL=http://your-host:11434/v1
```

**Import errors?**
```bash
# Run from project root
cd AgentFlow
python main.py
```

## Support

- [GitHub Issues](https://github.com/YOUR_USERNAME/AgentFlow/issues)
- [Documentation](docs/)
- [Contributing Guide](CONTRIBUTING.md)
