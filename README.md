# Project Name

Short description of what this project does.

---

## Requirements

- Python >= 3.10
- uv (Astral package manager)

Install uv:

```bash
curl -Ls https://astral.sh/uv/install.sh | sh
```

or

```bash
pip install uv
```

---

## Setup

Clone the repository:

```bash
git clone https://github.com/yourname/your-project.git
cd your-project
```

Create virtual environment and install dependencies:

```bash
uv venv
uv pip install -r pyproject.toml
```

If your project uses editable install:

```bash
uv pip install -e .
```

---

## Running the Project

If it is a module:

```bash
uv run python -m app.main
```

If it has an entry script:

```bash
uv run python main.py
```

If you defined a CLI in `pyproject.toml`:

```bash
uv run your-cli-command
```

---

## Development

Install dev dependencies:

```bash
uv pip install -r pyproject.toml --group dev
```

Run tests:

```bash
uv run pytest
```

Lint:

```bash
uv run ruff check .
```

Format:

```bash
uv run ruff format .
```

---

## Project Structure

```text
.
├── app/
├── tests/
├── pyproject.toml
├── README.md
```

---

## Environment Variables

Create a `.env` file:

```bash
cp .env.example .env
```

Example:

```env
APP_ENV=development
DEBUG=true
```

---

## Notes

- Always run commands using `uv run` to ensure environment isolation.
- Avoid mixing system `pip` with `uv` unless required.

---