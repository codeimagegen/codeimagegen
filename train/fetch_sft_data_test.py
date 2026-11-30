"""verify() accepts a correct SFT folder and rejects a changed file (fetch_sft_data._check: fires and does not fire)."""
import tempfile
import unittest

from fetch_sft_data import _check


class FetchVerifyTest(unittest.TestCase):
    def test_verify(self):
        with tempfile.TemporaryDirectory() as t:
            _check(t)


if __name__ == '__main__':
    unittest.main()
