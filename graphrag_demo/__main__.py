"""Start the web app: ``python -m graphrag_demo``."""

import uvicorn

from .config import get_settings


def main() -> None:
    settings = get_settings().server
    print(f"GraphRAG Patterns Explorer on http://{settings.host}:{settings.port}")
    uvicorn.run("graphrag_demo.api:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
