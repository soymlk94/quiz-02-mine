# Quiz 02: Explainability and Security

This quiz covers local explanations with LIME and adversarial attacks with the
Adversarial Robustness Toolbox (ART).

Read the instructions and function docstrings in `assignment/problem_01.py`
and `assignment/problem_02.py`. Enter your code in the marked answer areas.
Leave the supporting code outside those areas unchanged. Each problem is worth
20 points, for 40 points total. Each problem is independent.

Note that running Problem 02 directly downloads the MNIST dataset if it is not
already cached. Its pytest test runs offline without downloading MNIST.

Use Python 3.13 or newer and [uv](https://docs.astral.sh/uv/). From the
repository root, install dependencies and run any available tests with:

```bash
uv sync --locked
uv run pytest
```

The tests are expected to fail until the answers are filled in.

## Testing Individual Problems

Run tests from the repository root to check your work:

```bash
uv run python -m assignment.problem_01
uv run python -m assignment.problem_02
```

Check lint and formatting with:

```bash
uv run ruff check .
uv run ruff format --check .
```

Check types with:

```bash
uv run mypy .
```

## License

This repository is provided under the MIT license. See `LICENSE`.

## Contributing

Email Mauro Sanchirico at ms3978@camden.rutgers.edu (academic) or
sanchirico.mauro@gmail.com (personal) with questions, comments, bug reports, or
suggestions for improvement.
