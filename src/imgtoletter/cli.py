"""Command-line interface (train/evaluate commands will be added later)."""

import typer

app = typer.Typer(help="imgtoletter command-line tools")


@app.callback()
def main() -> None:
    """imgtoletter CLI."""
