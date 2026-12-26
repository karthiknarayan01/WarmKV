"""Start the server: python -m warmkv.server --model <name or folder>"""

import argparse
from dataclasses import fields

import uvicorn

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model.loader import load_model
from warmkv.model.number_format import FORMATS
from warmkv.pause.tool_names import find_tool_name
from warmkv.server.app import create_app
from warmkv.tokenizer import Tokenizer


def main() -> None:
    args = _parse_args()
    config = EngineConfig(**{f.name: getattr(args, f.name) for f in fields(EngineConfig)})
    dtype = FORMATS.get(args.dtype)
    model = load_model(args.model, dtype=dtype, quantize_bits=args.quantize_bits)
    tokenizer = Tokenizer(args.model)
    engine = Engine(model, config, find_tool=lambda reply: find_tool_name(tokenizer.decode(reply)))
    app = create_app(engine, tokenizer, args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a Llama model over HTTP.")
    parser.add_argument("--model", required=True, help="Hugging Face name or local folder")
    parser.add_argument(
        "--dtype",
        choices=["auto", *FORMATS],
        default="auto",
        help="Number format to run in. Auto takes the one this chip is fast at",
    )
    parser.add_argument("--quantize-bits", type=int, choices=[4, 8], help="Shrink the weights")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    _add_engine_options(parser)
    return parser.parse_args()


def _add_engine_options(parser: argparse.ArgumentParser) -> None:
    """Give every engine setting its own flag. `num_blocks` becomes `--num-blocks`."""
    for setting in fields(EngineConfig):
        flag = "--" + setting.name.replace("_", "-")
        if setting.type in (bool, "bool"):
            action = argparse.BooleanOptionalAction
            parser.add_argument(flag, action=action, default=setting.default)
        else:
            value_type = str if setting.default is None else type(setting.default)
            parser.add_argument(flag, type=value_type, default=setting.default)


if __name__ == "__main__":
    main()
