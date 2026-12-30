import unittest

from lib.utils.eval_utils import alignment_chunks


class AlignmentChunksTest(unittest.TestCase):
    def test_every_valid_frame_is_evaluated_once(self):
        for n in (0, 1, 99, 100, 101, 199, 200, 201, 300, 350):
            with self.subTest(n=n):
                chunks = list(alignment_chunks(n, 100))
                indices = [i for start, end in chunks for i in range(start, end)]
                self.assertEqual(indices, list(range(n)))
                self.assertTrue(all(start < end for start, end in chunks))

    def test_trailing_partial_window_stays_with_previous_window(self):
        self.assertEqual(list(alignment_chunks(201, 100)), [(0, 100), (100, 201)])
        self.assertEqual(list(alignment_chunks(200, 100)), [(0, 100), (100, 200)])
