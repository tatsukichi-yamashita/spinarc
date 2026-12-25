#!/usr/bin/env python3
"""Spinarc Python Quickstart: Causal Self-Correction, Conformal Triage, and Shadow Residualization."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import spinarc  # noqa: E402


def main() -> None:
    tools = [
        "Check credit card and checking account balance",
        {
            "name": "transfer_funds",
            "description": "Transfer money to a recipient bank account",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipient": {"type": "string"},
                    "amount": {"type": "number"},
                },
            },
        },
        "Reconcile ledger batch SKU_X9941_ALPHA for quarterly tax settlement",
        "Reconcile ledger batch SKU_Z8823_OMEGA for quarterly tax settlement",
    ]

    # Omit base_path to automatically load the bundled 8.28 MiB 4-teacher .spnx model:
    with spinarc.Router(alpha=0.02, audit_rate=0.05, scope_gate="bonferroni") as router:
        registered = router.register_tools_batch(
            tools,
            requires_args=[False, True, True, True],
        )
        t_balance, t_transfer, t_x9941, t_z8823 = [tid for tid, _ in registered]

        router.learn("What is my current bank account balance?", t_balance)
        router.learn("Send 50 dollars to Bob", t_transfer)
        router.compact()

        # Enable zero-label Lexical Shadow Residualization (auto-seeded from catalog texts):
        # preserves semantic paraphrase routing while disambiguating unseen exact SKU/API codes.
        router.enable_lexical_shadow()
        router.calibrate()

        d1 = router.route("Send 50 dollars to Bob — wait no, actually check my account balance")
        assert d1.tools[0] == t_balance
        print(f"[Self-Correction] action={d1.action} top_tool={d1.tools[0]} prob={d1.probs[0]:.3f}")

        d2 = router.route("Please run quarterly settlement on SKU_Z8823_OMEGA right away")
        assert d2.tools[0] == t_z8823
        print(f"[Shadow Residual] action={d2.action} top_tool={d2.tools[0]} prob={d2.probs[0]:.3f}")

        clauses, abstained = router.route_clauses(
            "Check my account balance and then transfer 50 dollars to Bob"
        )
        print(f"[Multi-Clause]    abstained={abstained} shortlist={clauses}")


if __name__ == "__main__":
    main()
