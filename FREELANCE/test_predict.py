import flask_cors
import unittest
from unittest.mock import Mock, mock_open, patch

from scipy.sparse import csr_matrix


class PredictionTests(unittest.TestCase):
    def test_feature_order_and_rounding(self):
        model, vectorizer = Mock(), Mock()
        vectorizer.transform.return_value = csr_matrix([[2, 3]])
        model.predict.return_value = [125.7]
        with patch('pickle.load', side_effect=[model, vectorizer]), patch('builtins.open', mock_open()):
            import app
        response = app.app.test_client().post('/predict', json={'skills': 'Python', 'timeline_days': '4'})
        vectorizer.transform.assert_called_once_with(['Python'])
        self.assertEqual(model.predict.call_args.args[0].toarray().tolist(), [[2, 3, -400]])
        self.assertEqual(response.json, {'predicted_price': 126})
