import argparse

import torch

from src.generation import load, stream
from src.tokenizer import Tokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="base")
    parser.add_argument("--prompt", default="Once upon a time")
    for key, value in dict(
        limit=100, k=40, p=0.95, temperature=0.8, penalty=1.0, seed=42
    ).items():
        parser.add_argument("--" + key, type=type(value), default=value)
    args = vars(parser.parse_args())
    name = args.pop("model")
    model = load(name, "cuda" if torch.cuda.is_available() else "cpu")
    tag = torch.load(
        f"checkpoints/{name}.best.pt", map_location="cpu", weights_only=True
    )["tag"]
    tok = Tokenizer.load(f"data/{tag}.json")
    print(args["prompt"], end="")
    for piece in stream(model, tok, **args):
        print(piece, end="", flush=True)
    print()
