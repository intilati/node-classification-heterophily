import json
import unittest
from pathlib import Path

from traffic.audit import audit, iou


class TrafficTests(unittest.TestCase):
    def test_coco(self):
        doc = json.loads(
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("traffic")
            .joinpath("example_synthetic.json")
            .read_text()
        )
        result = audit(doc)
        self.assertEqual(len(result["flags"]), 2)
        self.assertEqual(len(result["graphs"][0]["nodes"]), 3)
        self.assertEqual(result["graphs"][0]["edges"], [(1, 2), (1, 3), (2, 3)])
        self.assertEqual(result["flags"][1]["pair"], [1, 2])
        self.assertEqual(result["flags"][0]["annotation"], 4)

    def test_cross_frame_edges_and_crowds(self):
        frames = [{"id": j, "width": 120, "height": 100} for j in (1, 2, 3)]
        anns = [
            {
                "id": j,
                "image_id": j,
                "category_id": 4,
                "iscrowd": int(j == 3),
                "bbox": [0, 0, 15, 20],
            }
            for j in (1, 2, 3)
        ]
        result = audit(
            {
                "images": frames,
                "annotations": anns,
                "categories": [{"id": 4, "name": "car"}],
            }
        )
        self.assertTrue(all(not g["edges"] for g in result["graphs"]))
        self.assertEqual(result["valid_boxes_by_label"], {"car": 2})
        self.assertEqual(
            result["graphs"][0]["nodes"][0]["features"], [0.0625, 0.2, 0.125, 0.2]
        )
        self.assertFalse(result["graphs"][2]["nodes"])

    def test_invalid_input_and_overlap(self):
        self.assertAlmostEqual(iou([0, 0, 3, 3], [1, 0, 3, 3]), 0.5)
        self.assertEqual(iou([0, 0, 1, 1], [1, 0, 1, 1]), 0.0)
        with self.assertRaisesRegex(ValueError, "Invalid image width"):
            audit(
                {
                    "images": [{"id": 1, "width": 0, "height": 3}],
                    "categories": [],
                    "annotations": [],
                }
            )
        with self.assertRaisesRegex(ValueError, "Duplicate ID"):
            audit({"images": [{"id": 1}, {"id": 1}]})
