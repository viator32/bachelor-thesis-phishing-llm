import io,unittest
from compare import compare
from pathlib import Path
class Comparison(unittest.TestCase):
    def test_missing_is_visible(self):
        with Path(__file__).with_name('example.csv').open() as f:g=compare(f)
        self.assertEqual(g['all']['candidate']['coverage'],.75)
        self.assertEqual(g['all']['baseline']['fn'],1)
        self.assertEqual(g['source/synthetic-b']['candidate']['invalid'],1)
        self.assertEqual(g['month/2026-04']['candidate']['review_minutes'],2)
    def test_duplicate(self):
        with self.assertRaises(ValueError):
            compare(io.StringIO('id,date,source,label,baseline,candidate\na,2026-01-01,X,0,0,1\na,2026-01-01,X,0,1,1\n'))
