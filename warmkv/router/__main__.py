"""Start the router: python -m warmkv.router --workers http://127.0.0.1:8001 http://..."""

import argparse

import uvicorn

from warmkv.router.app import create_router
from warmkv.router.strategies import STRATEGIES


def main() -> None:
    parser = argparse.ArgumentParser(description="Spread requests over several servers.")
    parser.add_argument("--workers", nargs="+", required=True, help="Addresses of the servers")
    parser.add_argument("--strategy", choices=STRATEGIES, default="cache-aware")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_router(args.workers, STRATEGIES[args.strategy]())
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
