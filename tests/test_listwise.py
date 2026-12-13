import logging
import unittest
from unittest.mock import Mock

from flashrank import Ranker, RerankRequest


class TestListwiseRanking(unittest.TestCase):
    def setUp(self):
        self.ranker = Ranker.__new__(Ranker)
        self.ranker.logger = logging.getLogger(__name__)
        self.ranker.llm_model = Mock()

    def rerank(self, content, passages):
        self.ranker.llm_model.create_chat_completion.return_value = {
            "choices": [{"message": {"content": content}}]
        }
        return self.ranker.rerank(RerankRequest("query", passages))

    def test_invalid_permutations(self):
        passages = [{"text": str(i)} for i in range(3)]
        for content in ("[2] > [2] > [1]", "[2] > [1]", "[1] > [2] > [3] > [1]",
                        "[0] > [2] > [3]", "[1] > [4] > [2]"):
            with self.subTest(content=content):
                with self.assertRaisesRegex(ValueError, "permutation"):
                    self.rerank(content, passages)

    def test_complete_ranking_preserves_passages(self):
        passages = [{"text": "same", "id": i} for i in range(10)]
        content = " > ".join(f"[{i}]" for i in range(10, 0, -1))
        results = self.rerank(content, passages)
        self.assertEqual(len(results), len(passages))
        for actual, expected in zip(results, reversed(passages)):
            self.assertIs(actual, expected)
