"""Tests for Democritus decision metrics and token-budget nudging."""

from __future__ import annotations

import unittest
from unittest import mock

try:
    from functorflow_v3.democritus_decision_metrics import compute_batch_decision_state
except ModuleNotFoundError:
    from ..functorflow_v3.democritus_decision_metrics import compute_batch_decision_state

_PATCH_BUDGET_ENV = "functorflow_v3.democritus_decision_metrics.llm_token_budget_from_env"


class DemocritusDecisionMetricsTests(unittest.TestCase):
    def _minimal_synthesis(self) -> dict:
        return {
            "n_documents": 2,
            "support_summary": {
                "strong_support_count": 1,
                "provisional_support_count": 0,
                "diagnostic_support_count": 0,
                "disagreement_count": 0,
            },
            "topic_partition_summary": {"partition_count": 2, "multi_document_partition_count": 1},
            "homotopy_summary": {"cross_document_class_count": 2, "coherent_cross_document_count": 1},
        }

    def test_no_token_budget_skips_budget_fields(self) -> None:
        with mock.patch(_PATCH_BUDGET_ENV, return_value=None):
            state = compute_batch_decision_state(
                corpus_synthesis=self._minimal_synthesis(),
                llm_usage={"total_tokens": 1000, "by_agent": []},
                total_documents=3,
                status="running",
                previous_state=None,
                token_budget_tokens=None,
            )
        self.assertIsNone(state.get("token_budget_tokens"))

    def _synthesis(self, *, strong: int) -> dict:
        return {
            "n_documents": 2,
            "support_summary": {
                "strong_support_count": strong,
                "provisional_support_count": 0,
                "diagnostic_support_count": 0,
                "disagreement_count": 0,
            },
            "topic_partition_summary": {"partition_count": 2, "multi_document_partition_count": 1},
            "homotopy_summary": {"cross_document_class_count": 2, "coherent_cross_document_count": 1},
        }

    def test_token_budget_nudges_continue_down_when_budget_mostly_spent(self) -> None:
        """Strong-support jump forces baseline ``continue``; low fraction remaining triggers budget nudge."""
        previous = compute_batch_decision_state(
            corpus_synthesis=self._synthesis(strong=0),
            llm_usage={"total_tokens": 2000, "by_agent": []},
            total_documents=3,
            status="running",
            previous_state=None,
            token_budget_tokens=50_000,
        )
        state = compute_batch_decision_state(
            corpus_synthesis=self._synthesis(strong=3),
            llm_usage={"total_tokens": 48_000, "by_agent": []},
            total_documents=3,
            status="running",
            previous_state=previous,
            token_budget_tokens=50_000,
        )
        self.assertEqual(state.get("token_budget_remaining"), 2000)
        self.assertLessEqual(float(state.get("token_budget_fraction_remaining") or 1.0), 0.05)
        self.assertEqual(state.get("baseline_recommended_action"), "continue")
        self.assertNotEqual(state.get("recommended_action"), "continue")
        self.assertTrue(state.get("token_budget_adjusted_action"))

    def test_token_budget_exhaustion_recommends_stop(self) -> None:
        state = compute_batch_decision_state(
            corpus_synthesis=self._minimal_synthesis(),
            llm_usage={"total_tokens": 10_000, "by_agent": []},
            total_documents=3,
            status="running",
            previous_state=None,
            token_budget_tokens=10_000,
        )
        self.assertEqual(state.get("token_budget_remaining"), 0)
        self.assertEqual(state.get("recommended_action"), "stop")


if __name__ == "__main__":
    unittest.main()
