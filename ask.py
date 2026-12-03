"""CLI for the live demo.

  python ask.py "What VPN server should I use?"      # one question
  python ask.py --debug "ZenTunnel shows ZT-401"     # also show retrieval trace
  python ask.py                                      # interactive mode
"""
import json
import sys

from assistant import answer_with_trace


def show(question: str, debug: bool) -> None:
    result, trace = answer_with_trace(question)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if debug:
        print(f"  masked   : {trace['masked_question']}")
        print(f"  vectors  : {trace.get('vector_backend')}")
        for doc_id, section, score, via in trace["retrieved"]:
            print(f"  retrieved: {score:.3f}  {doc_id:<7} {section:<28} via {'+'.join(via)}")
        print(f"  event    : {trace['event']}   cached: {trace['cached']}   "
              f"latency: {trace['latency_ms']} ms  {trace.get('timings') or ''}")
    print()


def main() -> None:
    args = sys.argv[1:]
    debug = "--debug" in args
    args = [a for a in args if a != "--debug"]
    if args:
        show(" ".join(args), debug)
        return
    print("Vectra IT assistant - type a question (blank line to quit)\n")
    while (q := input("> ").strip()):
        show(q, debug)


if __name__ == "__main__":
    main()
