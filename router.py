"""Collect Gemini answers, train and evaluate locally, or route a question."""

import argparse
import math
from pathlib import Path

from dotenv import load_dotenv

from collect_data import collect, verify_access
from routing_agent import ask, evaluate_difficulty, train


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Expected a finite nonnegative number.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/stem-gemini-35"))
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-model", help="Verify Gemini access with one small Google AI Studio request.")
    check.add_argument("--source-run-dir", type=Path, default=Path("runs/stem"))
    check.set_defaults(run=verify_access)
    collection = commands.add_parser("collect", help="Reuse saved Groq answers and collect missing Gemini answers.")
    collection.add_argument("--source-run-dir", type=Path, default=Path("runs/stem"))
    collection.add_argument("--interval", type=nonnegative, default=1.0, help="Seconds between request starts.")
    collection.add_argument("--max-requests", type=int, help="Maximum Gemini requests in this invocation.")
    collection.add_argument("--retry-uncertain", action="store_true",
                            help="Explicitly retry one interrupted or ambiguous request after reviewing it.")
    collection.set_defaults(run=collect)
    training = commands.add_parser("train", help="Train the classifier and evaluate the three strategies offline.")
    training.add_argument("--output-dir", type=Path, help="Write reports and model to a separate directory.")
    training.add_argument("--validation-error-budget", type=int, default=0,
                          help="Maximum extra validation errors versus the best candidate (default: 0).")
    training.add_argument("--usd-per-second", type=nonnegative, default=0.00001)
    training.set_defaults(run=train)
    difficulty = commands.add_parser("evaluate-difficulty", help="Replay the rule-based difficulty policy offline.")
    difficulty.add_argument("--output-dir", type=Path, help="Write comparison reports to an empty directory.")
    difficulty.set_defaults(run=evaluate_difficulty)
    inference = commands.add_parser("ask", help="Show the selected model without an API call by default.")
    inference.add_argument("--policy", choices=("difficulty", "ml"), default="difficulty")
    inference.add_argument("--live", action="store_true", help="Call the selected provider and show its answer.")
    inference.add_argument("question")
    inference.add_argument("choices", nargs=4)
    inference.set_defaults(run=ask)
    args = parser.parse_args()
    if args.command == "collect":
        if args.max_requests is not None and args.max_requests < 1:
            parser.error("--max-requests must be positive.")
    if args.command == "train" and args.validation_error_budget < 0:
        parser.error("The validation error budget must be nonnegative.")
    load_dotenv(Path(__file__).with_name(".env"))
    args.run(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
