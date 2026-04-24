import unittest

from app import app


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_homepage_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Fake News Detector", response.get_data(as_text=True))

    def test_predict_returns_classifier_output(self):
        response = self.client.post(
            "/predict",
            json={
                "text": "The Reserve Bank of India increased interest rates to control inflation."
            },
        )
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertIn(payload["prediction"], {"FAKE", "REAL"})
        self.assertIn(payload["route"], {"AUTO_DECISION", "HUMAN_REVIEW"})
        self.assertIn("confidence", payload)

    def test_predict_requires_text(self):
        response = self.client.post("/predict", json={})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
