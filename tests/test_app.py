import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/"app.py"

class DashboardTests(unittest.TestCase):
    def test_dashboard_and_two_scenarios(self):
        app=AppTest.from_file(str(APP),default_timeout=40).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value,"Payment Risk Lab")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        score_default=float(app.metric[-2].value.rstrip("%"))
        app.number_input[0].set_value(5000.)
        app.checkbox[0].set_value(True)
        app.checkbox[1].set_value(True)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        score_alt=float(app.metric[-2].value.rstrip("%"))
        self.assertGreater(score_alt,score_default)
        self.assertTrue(0<=score_default<=100 and 0<=score_alt<=100)

if __name__=="__main__":
    unittest.main()
