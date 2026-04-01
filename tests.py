"""
tests.py — unit & integration tests for the Spam Email Classifier.
Run with:  python -m pytest tests.py -v
       or: python tests.py
"""

import os
import sys
import unittest

# Ensure project root is on the path when run directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ══════════════════════════════════════════════════════════════════════════════
# Preprocessing tests
# ══════════════════════════════════════════════════════════════════════════════

class TestPreprocessText(unittest.TestCase):
    """Tests for utils.preprocess_text."""

    def setUp(self):
        from utils import preprocess_text
        self.preprocess = preprocess_text

    def test_lowercasing(self):
        result = self.preprocess("HELLO WORLD")
        self.assertEqual(result, result.lower())

    def test_removes_numbers(self):
        result = self.preprocess("Win 1000 dollars now")
        self.assertNotIn('1000', result)

    def test_removes_special_chars(self):
        result = self.preprocess("Click here!!! Free$$$ prize??")
        for char in ('!', '$', '?'):
            self.assertNotIn(char, result)

    def test_removes_stopwords(self):
        result = self.preprocess("this is a test email")
        # Check that the common stopwords are not present as standalone tokens
        words = result.split()
        for stopword in ('is', 'a', 'this'):
            self.assertNotIn(stopword, words)

    def test_empty_string_returns_empty(self):
        self.assertEqual(self.preprocess(""), "")

    def test_only_numbers_returns_empty(self):
        self.assertEqual(self.preprocess("12345 67890"), "")

    def test_only_stopwords_returns_empty(self):
        result = self.preprocess("the is a an of in")
        self.assertEqual(result.strip(), "")

    def test_short_words_removed(self):
        # words of length <= 2 are dropped
        result = self.preprocess("go to it")
        self.assertNotIn(" go ", f" {result} ")

    def test_stemming_applied(self):
        # "running" and "runs" should both reduce to the same Porter stem
        r1 = self.preprocess("running")
        r2 = self.preprocess("runs")
        self.assertEqual(r1, r2)

    def test_typical_spam(self):
        result = self.preprocess("Congratulations! You won a FREE prize. Click NOW.")
        self.assertIn('congratul', result)  # stemmed form
        self.assertGreater(len(result), 0)

    def test_typical_ham(self):
        result = self.preprocess("Can we meet for lunch tomorrow?")
        self.assertGreater(len(result), 0)


# ══════════════════════════════════════════════════════════════════════════════
# Prediction tests (requires trained model file)
# ══════════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(
    os.path.exists(os.path.join(os.path.dirname(__file__), 'best_hybrid_model.pkl')),
    "Skipped: best_hybrid_model.pkl not found — run hybrid_spam_classifier.py first",
)
class TestPredictEmail(unittest.TestCase):
    """Tests for utils.predict_email using the saved model."""

    @classmethod
    def setUpClass(cls):
        import joblib
        import config
        from utils import predict_email
        cls.model_info   = joblib.load(config.MODEL_PATH)
        cls.predict      = staticmethod(predict_email)

    def _predict(self, text):
        return self.predict(text, self.model_info)

    def test_returns_required_keys(self):
        result = self._predict("Hello, how are you?")
        for key in ('prediction', 'confidence', 'spam_probability', 'ham_probability'):
            self.assertIn(key, result)

    def test_prediction_is_spam_or_ham(self):
        result = self._predict("Test email")
        self.assertIn(result['prediction'], ('SPAM', 'HAM'))

    def test_probabilities_sum_to_100(self):
        result = self._predict("Free prize winner click now")
        total = result['spam_probability'] + result['ham_probability']
        self.assertAlmostEqual(total, 100.0, places=1)

    def test_confidence_in_range(self):
        result = self._predict("Normal email to a friend")
        self.assertGreaterEqual(result['confidence'], 0)
        self.assertLessEqual(result['confidence'], 100)

    def test_obvious_spam_classified_correctly(self):
        result = self._predict(
            "WINNER!! You have been selected. Call now to claim your FREE cash prize!"
        )
        self.assertEqual(result['prediction'], 'SPAM')

    def test_obvious_ham_classified_correctly(self):
        result = self._predict(
            "Hi, just checking in. Hope you had a good weekend. See you Monday."
        )
        self.assertEqual(result['prediction'], 'HAM')

    def test_empty_after_preprocessing_returns_ham(self):
        # Text that reduces to empty after preprocessing should default to HAM/50%
        result = self._predict("!!! ??? 123 456")
        self.assertEqual(result['prediction'], 'HAM')
        self.assertAlmostEqual(result['confidence'], 50.0, places=0)

    def test_unicode_input_handled(self):
        result = self._predict("Félicitations! Vous avez gagné un prix.")
        self.assertIn(result['prediction'], ('SPAM', 'HAM'))


# ══════════════════════════════════════════════════════════════════════════════
# Flask integration tests
# ══════════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(
    os.path.exists(os.path.join(os.path.dirname(__file__), 'best_hybrid_model.pkl')),
    "Skipped: best_hybrid_model.pkl not found — run hybrid_spam_classifier.py first",
)
class TestFlaskApp(unittest.TestCase):
    """Integration tests for Flask endpoints."""

    @classmethod
    def setUpClass(cls):
        from app import app
        app.config['TESTING'] = True
        cls.client = app.test_client()

    def test_home_returns_200(self):
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)

    def test_health_endpoint(self):
        res = self.client.get('/health')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'ok')
        self.assertTrue(data['model_loaded'])

    def test_test_endpoint(self):
        res = self.client.get('/test')
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()['status'], 'ok')

    def test_predict_valid_spam(self):
        res = self.client.post(
            '/predict',
            json={'email': 'FREE prize! Click here to claim your reward now!'},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn('prediction', data)
        self.assertIn(data['prediction'], ('SPAM', 'HAM'))

    def test_predict_valid_ham(self):
        res = self.client.post(
            '/predict',
            json={'email': 'Hi, are you free for a coffee tomorrow morning?'},
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn('prediction', res.get_json())

    def test_predict_empty_body_returns_400(self):
        res = self.client.post('/predict', json={'email': ''})
        self.assertEqual(res.status_code, 400)

    def test_predict_missing_email_key_returns_400(self):
        res = self.client.post('/predict', json={})
        self.assertEqual(res.status_code, 400)

    def test_predict_no_json_returns_400(self):
        res = self.client.post('/predict', data='not json',
                               content_type='text/plain')
        self.assertEqual(res.status_code, 400)


# ══════════════════════════════════════════════════════════════════════════════
# Runner
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    unittest.main(verbosity=2)
