"""Allow running PaperBot via `python -m paperbot`."""

from paperbot.main import cli


def main() -> int:
    """Invoke the CLI entrypoint."""
    result = cli()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
