"""R2 synthetic regression test; no real EEG recording is downloaded."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pandas as pd
import r2_checks
from r2_validation import compare_release_logs


class R2IntegrationTests(unittest.TestCase):
    def test_candidate_pipeline_and_isolation(self):
        r2_checks.test_r2()


class SharedBehaviourScoringTests(unittest.TestCase):
    """Bản score_trials/match_onsets trong eegproj phải chấm giống bản candidate của R2."""

    def test_rt_window_edges_are_inclusive(self):
        from eegproj.preprocessing.behaviour import score_trials

        # 12.4 - 11.0 lớn hơn 1.4 một chút do số thực; vẫn phải tính là trúng
        table = pd.DataFrame({"onset": [0.0, 0.1, 11.0, 12.4], "event_type": ["S  6", "S  1", "S  6", "S  1"]})
        self.assertEqual(score_trials(table, 0.1, 1.4).correct.tolist(), [True, True])
        self.assertEqual(
            list(score_trials(table.iloc[:0], 0.1, 1.4).columns), ["onset_s", "condition", "correct", "rt"]
        )

    def test_match_onsets_handles_empty_input(self):
        import numpy as np

        from eegproj.preprocessing.behaviour import match_onsets

        self.assertEqual(match_onsets(np.array([]), np.array([])).size, 0)
        with self.assertRaises(ValueError):
            match_onsets(np.array([1.0]), np.array([]))


class ReleaseQCAnnotationsTests(unittest.TestCase):
    def test_qc_annotations_can_be_added_without_changing_scientific_data(self):
        source = pd.DataFrame({"subject": ["sub-01"], "target_after": [61], "visual_review": ["pending"]})
        reviewed = source.assign(visual_review="summary_plots_reviewed", visual_review_by="Codex")
        compare_release_logs(source, reviewed)

    def test_scientific_count_change_cannot_be_hidden_as_qc_update(self):
        source = pd.DataFrame({"subject": ["sub-01"], "target_after": [61], "visual_review": ["pending"]})
        with self.assertRaises(AssertionError):
            compare_release_logs(source, source.assign(target_after=62, visual_review="reviewed"))
