import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from audit import audit, read_run


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name) / "data"
        shutil.copytree(Path(__file__).with_name("data"), self.data)

    def test_measurements(self):
        path = self.data / "gemv-graph.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for bad in (rows[:-1], rows + [rows[0]],
                    *[[dict(rows[0], **change)] + rows[1:] for change in (
                        dict(median_us="0"), dict(batch_1_us="nan"), dict(n="1"),
                        dict(route="F.linear"), dict(relative_l2_error="-1"),
                        dict(cuda_kernel_names=json.dumps(["x"] * 19 + ["y"])),
                    )]):
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(bad)
            with self.assertRaises(ValueError):
                read_run(self.data, "gemv", True)

    def test_metadata(self):
        path = self.data / "gemv.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), driver="other")))
        with self.assertRaisesRegex(ValueError, "inconsistent environments"):
            audit(self.data)


if __name__ == "__main__":
    unittest.main()
