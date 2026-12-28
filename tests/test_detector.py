import unittest

from engine.detect import ASSETS, Detector, np
from engine.vision import boxes, roi, supplement


class TestInspection(unittest.TestCase):
    def test_low_contrast(self):
        d = np.zeros((300, 300), np.uint8)
        d[100:115, 100:120] = 70
        self.assertFalse(boxes(d, 100, 0))
        self.assertEqual(len(supplement(d, [], np.full_like(d, 200))), 1)
        self.assertFalse(supplement(d, [], np.full_like(d, 50)))

    def test_border(self):
        self.assertEqual(
            roi(np.zeros((400, 500), np.uint8), [0, 0, 30, 40], 224).shape, (224, 224)
        )

    @unittest.skipUnless((ASSETS / "contrast.pt").exists(), "Local weights required")
    def test_reference(self):
        model = Detector()
        ref = model.template("1_0")[2]
        self.assertEqual(model.inspect(ref, "1_0")["decision"], "NO_ALARM")
        self.assertEqual(model.inspect(ref[:50], "1_0")["decision"], "SIZE_REVIEW")
