import argparse
from src.models.registry import promote_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("--stage", default="production")
    args = parser.parse_args()
    promote_model(args.version, args.stage)
    print(f"Promoted {args.version} to {args.stage}")
