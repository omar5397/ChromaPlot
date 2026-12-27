"""Entry point for ChromaPlot GRBL Studio."""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.desktop import ChromaPlotStudio  # noqa: E402


def main():
    """Start the ChromaPlot desktop application."""
    try:
        app = ChromaPlotStudio()
    except Exception as exc:
        # A windowed launch has no console for a traceback; still report
        # the failure on stderr instead of exiting silently.
        print(f'ChromaPlot Studio failed to start: {exc}', file=sys.stderr)
        raise
    app.mainloop()


if __name__ == '__main__':
    main()
