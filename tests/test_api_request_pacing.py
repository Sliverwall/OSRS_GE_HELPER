import unittest
from unittest.mock import patch

from modules import utils


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.delays = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.delays.append(seconds)
        self.now += seconds


class ApiRequestPacingTests(unittest.TestCase):
    def test_requests_are_spaced_by_the_configured_minimum(self):
        clock = FakeClock()
        with (
            patch.object(utils, "_LAST_API_REQUEST_STARTED", None),
            patch("modules.utils.time.monotonic", clock.monotonic),
            patch("modules.utils.time.sleep", clock.sleep),
            patch("modules.utils.requests.get") as request,
        ):
            utils.get_API_request("https://example.invalid/first", {})
            utils.get_API_request("https://example.invalid/second", {})

        self.assertEqual(request.call_count, 2)
        self.assertEqual(clock.delays, [utils.config.API_REQUEST_INTERVAL_SECONDS])


if __name__ == "__main__":
    unittest.main()
