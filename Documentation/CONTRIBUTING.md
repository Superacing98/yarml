# Contributing to yarML

Thank you for considering contributing to yarML! This document provides guidelines and instructions for contributing to the project.

## Code of Conduct

- Be respectful and inclusive
- Focus on the code, not the person
- Assume good intent
- Help others grow and learn

## How Can I Contribute?

### Reporting Bugs

**Before submitting a bug report:**
- Check if the issue already exists
- Try to reproduce with latest version
- Gather as much information as possible

**When reporting, include:**
```
- OS and Python version
- Steps to reproduce
- Expected behavior
- Actual behavior
- Error messages/traceback
- Any relevant sample files (sanitized)
```

### Suggesting Enhancements

- Use clear, descriptive title
- Provide detailed description
- List expected benefits
- Provide code examples if applicable
- Reference similar features in other tools

### Pull Requests

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/yarml.git
   cd yarml
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b bugfix/issue-description
   ```

3. **Install development dependencies**
   ```bash
   pip install -r requirements-dev.txt
   ```

4. **Make your changes**
   - Follow PEP 8 style guide
   - Add type hints
   - Write descriptive commit messages
   - Add tests for new functionality

5. **Test your changes**
   ```bash
   pytest tests/
   black .
   flake8 .
   mypy .
   ```

6. **Commit and push**
   ```bash
   git add .
   git commit -m "feat: description of changes"
   git push origin feature/your-feature-name
   ```

7. **Submit pull request**
   - Reference related issues: "Fixes #123"
   - Describe changes clearly
   - Include testing notes
   - Ensure CI/CD passes

## Development Setup

### Environment Setup
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install
```

### Running Tests
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_tokenizer.py

# Run with coverage
pytest --cov=yarml tests/

# Run with verbose output
pytest -v
```

### Code Quality
```bash
# Format code
black .

# Check linting
flake8 .

# Type checking
mypy .

# Security checks
bandit -r yarml/
```

## Project Structure

```
yarml/
├── yarGen.py              # Main entry point
├── crea_dataset.py        # Dataset utilities
├── feature_engineering.py # Feature extraction
├── tokenizer.py          # Tokenization
├── train_model_tf.py     # Model training
├── tf_scorer.py          # Inference
├── tests/                # Test suite
├── docs/                 # Documentation
└── examples/             # Usage examples
```

## Commit Message Guidelines

Use the Conventional Commits format:

```
type(scope): subject

body

footer
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation
- `style`: Code style (no logic changes)
- `refactor`: Code refactoring
- `perf`: Performance improvement
- `test`: Test addition/modification
- `chore`: Build, dependencies, etc.

**Examples:**
```
feat(ml): add GPU optimization for CNN training
fix(tokenizer): handle edge case with special characters
docs(readme): update installation instructions
test(scorer): add unit tests for confidence thresholds
```

## Areas for Contribution

### High Priority
- [ ] Improve model accuracy on edge cases
- [ ] Add support for more binary formats (ELF, Mach-O)
- [ ] Performance optimization for large datasets
- [ ] Comprehensive test coverage

### Medium Priority
- [ ] Additional feature engineering methods
- [ ] Support for different ML architectures (LSTM, Transformers)
- [ ] Visualization tools for rule analysis
- [ ] Integration with other security tools

### Low Priority
- [ ] Documentation improvements
- [ ] Example scripts
- [ ] UI/Dashboard development
- [ ] Additional language support

## Testing

### Unit Tests
```python
# tests/test_feature_engineering.py
def test_entropy_calculation():
    from yarml.feature_engineering import FeatureEngineer
    
    engineer = FeatureEngineer()
    entropy = engineer.calculate_entropy("aaa")
    assert entropy == 0.0
    
    entropy = engineer.calculate_entropy("abcd")
    assert entropy > 1.5
```

### Integration Tests
```python
# tests/test_integration.py
def test_end_to_end_rule_generation(tmp_path):
    # Test complete pipeline
    malware_dir = tmp_path / "malware"
    # ... setup test data ...
    
    result = generate_yara_rule(...)
    assert "rule " in result
```

### Test Coverage Goals
- Minimum: 80%
- Target: 90%+
- Critical paths: 100%

## Documentation

### Docstring Format
```python
def function_name(param1: str, param2: int) -> bool:
    """Short description.
    
    Longer description explaining functionality,
    edge cases, and usage patterns.
    
    Args:
        param1: Description of param1
        param2: Description of param2
    
    Returns:
        Description of return value
    
    Raises:
        ValueError: When validation fails
        FileNotFoundError: When file not found
    
    Example:
        >>> result = function_name("test", 42)
        >>> print(result)
        True
    """
```

### Type Hints
```python
from typing import List, Dict, Optional, Tuple

def process_strings(
    strings: List[str],
    config: Optional[Dict[str, any]] = None
) -> Tuple[List[str], Dict[str, float]]:
    """Process and score strings."""
```

## Performance Considerations

- Profile code before and after changes
- Use vectorized NumPy/Pandas operations
- Batch process data when possible
- Cache expensive computations
- Document performance impact

## Security

- Never commit secrets (API keys, passwords)
- Validate all user input
- Handle exceptions gracefully
- Be cautious with external data
- Report security issues privately

## Release Process

Maintainers follow semantic versioning:
- MAJOR: Breaking changes
- MINOR: New features (backwards compatible)
- PATCH: Bug fixes

Release process:
1. Update version in `__init__.py`
2. Update CHANGELOG.md
3. Tag release: `git tag v0.26.0`
4. Create GitHub release
5. PyPI upload (if applicable)

## Getting Help

- **Questions**: Use GitHub Discussions
- **Issues**: Search existing issues first
- **Chat**: Join our community Discord (if available)
- **Email**: Contact maintainers

## Recognition

Contributors will be:
- Added to CONTRIBUTORS.md
- Mentioned in release notes
- Listed in README (by request)

---

**Thank you for contributing to yarML!** 🎉
