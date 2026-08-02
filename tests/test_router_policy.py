import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(
    0,
    str(ROOT / "code" / "evaluation"),
)

from router import (
    RoutingContext,
    apply_routing_policy,
)


class RoutingPolicyTests(unittest.TestCase):
    def test_high_risk_is_muted(self) -> None:
        decision = apply_routing_policy(
            {
                "notify": 0.8,
                "digest": 0.1,
                "mute": 0.1,
            },
            RoutingContext(
                risk_score=0.95,
                urgency_score=0.95,
                relationship_score=0.9,
            ),
        )

        self.assertEqual(
            decision.action,
            "mute",
        )

    def test_safe_urgent_notifies(self) -> None:
        decision = apply_routing_policy(
            {
                "notify": 0.2,
                "digest": 0.3,
                "mute": 0.5,
            },
            RoutingContext(
                risk_score=0.1,
                urgency_score=0.9,
                relationship_score=0.3,
            ),
        )

        self.assertEqual(
            decision.action,
            "notify",
        )

    def test_muted_group_digests(self) -> None:
        decision = apply_routing_policy(
            {
                "notify": 0.7,
                "digest": 0.2,
                "mute": 0.1,
            },
            RoutingContext(
                risk_score=0.1,
                urgency_score=0.2,
                relationship_score=0.3,
                group_muted=True,
            ),
        )

        self.assertEqual(
            decision.action,
            "digest",
        )


if __name__ == "__main__":
    unittest.main()
