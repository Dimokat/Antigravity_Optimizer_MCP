# Contributing to Antigravity Optimizer MCP

Thank you for your interest in contributing to the Antigravity Optimizer MCP server! We welcome bug reports, feature requests, and pull requests.

## Development Setup

1. **Fork the repository** and clone it locally.
2. **Install dependencies**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Prewarm the Models**:
   To avoid timeouts during testing, download the embedded models:
   ```bash
   python prewarm.py
   ```
4. **Check your Setup**:
   Ensure dependencies are available:
   ```bash
   python health_check.py
   ```

## Creating a Pull Request

1. **Branch cleanly**: Create a new branch for your feature or bug fix (`git checkout -b feature/my-cool-feature`).
2. **Test your changes**: Please verify that new tools properly handle errors and don't output excessive text to the standard out. Remember that any text printed to standard output might break the FastMCP JSON-RPC JSON format!
3. **Submit the Pull Request**: Outline what you've done and reference any open issues.

## Guidelines

- **Keep tool outputs minimal**: MCP tools should give concise summaries to agents when possible, using `prune_context` for very large returned texts.
- **Maintain lazy loading bounds**: Do not globally import heavy libraries (like `fastembed` or Torch) at the top of the file, as it introduces latency to the MCP server boot time. Use `get_model()` where needed.

Happy hacking!
