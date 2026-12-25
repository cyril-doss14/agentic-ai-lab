"""Run evidence-first agent demonstrations. Offline is default."""
import argparse
import json
from pathlib import Path

from agents import career, incident, risk
from agents.provider import model_callable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", choices=["career", "risk", "incident"])
    parser.add_argument("--provider", choices=["offline", "local", "cloud"], default="offline")
    parser.add_argument("--question", help="Risk-agent evidence question (synthetic prompts only with a provider).")
    parser.add_argument("--input", type=Path, help="Career-only local JSON input.")
    parser.add_argument("--approve", help="Exact hash from a previously reviewed career report.")
    args = parser.parse_args(argv)

    if args.agent != "career" and (args.input or args.approve):
        parser.error("--input and --approve are career-only.")
    if args.agent != "risk" and args.question:
        parser.error("--question is risk-only.")
    if args.input and args.provider != "offline":
        parser.error("Provider demonstrations require built-in synthetic input.")
    if args.approve and not args.input:
        parser.error("--approve requires an exact saved report supplied with --input.")
    if args.question and args.provider != "offline":
        parser.error("Provider demonstrations use the built-in synthetic question.")

    try:
        model = model_callable(args.provider)
        if args.agent == "career":
            data = json.loads(args.input.read_text(encoding="utf-8")) if args.input else career.demo()
            if args.approve:
                result = career.approve(data, args.approve)
            else:
                result = career.plan(data, model)
        elif args.agent == "risk":
            result = risk.RiskAnalystAgent().run(args.question or "Evaluate this synthetic model", model)
        else:
            result = incident.respond(incident.synthetic_data(), model)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
