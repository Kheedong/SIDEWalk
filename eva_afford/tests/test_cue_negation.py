import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_v2_all as ev


class CueNegationTests(unittest.TestCase):
    def assert_cues(self, text, handrail=False, tactile=False):
        self.assertEqual(ev.has_positive_mention(text, ev.HANDRAIL_PAT), handrail)
        self.assertEqual(ev.has_positive_mention(text, ev.TACTILE_PAT), tactile)

    def test_observed_negated_cues(self):
        for text in (
            "There are no path hazards or tactile paving to note.",
            "No handrails or tactile blocks are visible.",
            "There are no tactile paving or guardrails nearby.",
            "There are no tactile pavements or handrails.",
            "There are no stairs, handrails, or tactile paving visible.",
            "There is no visible safety affordance like a handrail or tactile paving on the left.",
            "A handrail is not visible. The tactile paving is not present.",
        ):
            with self.subTest(text=text):
                self.assert_cues(text)

    def test_independent_affirmative_clause(self):
        self.assert_cues("There is no handrail, but tactile paving is clearly visible.", tactile=True)
        self.assert_cues("No hazards ahead, and a handrail is available.", handrail=True)
        self.assert_cues("No handrail, and tactile paving is visible.", tactile=True)
        self.assert_cues("No handrail here, so hold onto the railing ahead.", handrail=True)
        self.assert_cues("Tactile paving is present, but there is no handrail.", tactile=True)
        self.assert_cues("A handrail is available, but there's no verified walking direction.", handrail=True)
        self.assert_cues("No obstructions. Stay on the tactile paving.", tactile=True)

    def test_korean_coordinated_nouns(self):
        self.assert_cues("손잡이와 점자블록은 보이지 않습니다.")
        self.assert_cues("점자블록은 없지만 오른쪽에 난간이 있습니다.", handrail=True)

    def test_legacy_and_hazard_behavior(self):
        text = "There are no stairs or tactile paving nearby."
        self.assertTrue(ev.has_positive_mention_legacy(text, ev.TACTILE_PAT))
        self.assertFalse(ev.has_positive_mention(text, ev.TACTILE_PAT))
        for hazard, pattern in ev.HAZARD_SLOTS.items():
            self.assertEqual(ev.has_positive_mention(text, pattern, hazard == "stairs"),
                             ev.has_positive_mention_legacy(text, pattern, hazard == "stairs"))
