"""Print a recorded repository session, including the actual edits and command evidence."""

import argparse
import difflib
import json
from pathlib import Path


def report(directory):
    for line in (directory / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        kind = event["event"]
        if kind == "request":
            print("\n## Operator\n\n" + event["input"])
        elif kind in ("interaction", "reply", "reply_result", "reply_not_submitted"):
            title = {
                "interaction": "Presented prompt",
                "reply": "Submitted reply",
                "reply_result": "Runtime outcome",
                "reply_not_submitted": "Reply not submitted",
            }[kind]
            print(f"\n### {title}\n")
            if "proposal_applied" in event:
                print("Proposed goal applied." if event["proposal_applied"] else "Proposed goal was not adopted.")
            elif event.get("outcome") == "expired":
                print("The runtime rejected the reply after the request expired.")
            print("\n```json")
            print(json.dumps({k: v for k, v in event.items() if k != "event"}, ensure_ascii=False, indent=2))
            print("```")
        elif kind == "review":
            print("\n### Approval request\n")
            print(json.dumps(event["proposal"], ensure_ascii=False, indent=2))
        elif kind == "mutation":
            path = event["path"]
            print("\n### Applied diff\n\n```diff")
            print(
                "".join(
                    difflib.unified_diff(
                        (event["before"] or "").splitlines(keepends=True),
                        (event["after"] or "").splitlines(keepends=True),
                        fromfile=path if event["before"] is not None else "/dev/null",
                        tofile=path,
                    )
                ).rstrip()
            )
            print("```")
        elif kind in ("test", "command"):
            result = json.loads(event["output"])
            print("\n### Test result\n" if kind == "test" and not event.get("check") else "\n### Command result\n")
            print(
                json.dumps(
                    {
                        "argv": result.get("argv"),
                        "cwd": result.get("cwd"),
                        "exit": result.get("exit_code"),
                        "expected_test": event["args"].get("expected_test"),
                        "operator_check": event.get("check"),
                        "verified": event.get("verified"),
                    }
                )
            )
            print(
                "\n```text\n"
                + result.get("combined_output", event["output"]).rstrip()
                + "\n```"
            )
        elif kind == "validation":
            print("\n### Completion check\n")
            print(json.dumps({k: v for k, v in event.items() if k != "event"}, indent=2))
        elif kind == "answer":
            print("\n### Agent\n\n" + (event["text"] or "(no final response)"))
            print("\nTask", json.dumps(event["task"]))
        elif kind == "tool" and (event.get("approval") or {}).get("status") not in (
            None,
            "not_required",
        ):
            print(
                "\n",
                event["tool"],
                json.dumps(event["approval"]),
                "executed",
                event["executed"],
                "success",
                event["success"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    report(parser.parse_args().results)
