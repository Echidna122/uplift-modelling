import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_controls(self):
        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=45).run()
        self.assertFalse(app.exception, str(app.exception))
        self.assertEqual(len(app.tabs), 3)
        app.radio[0].set_value("Gain above random").run()
        self.assertFalse(app.exception)
        app.slider[0].set_value(100).run()
        self.assertFalse(app.exception)
        self.assertAlmostEqual(float(app.metric[3].value), 0)
        app.number_input[1].set_value(0.0).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[4].value, "0")
        self.assertEqual(app.metric[7].value, "N/A")
        app.number_input[2].set_value(0.0).run()
        self.assertFalse(app.exception)
        self.assertNotEqual(app.metric[4].value, "0")
        self.assertEqual(app.metric[7].value, "N/A")
        app.number_input[3].set_value(0.0).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[4].value, "0")
