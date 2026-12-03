import tempfile
import unittest
from pathlib import Path

from attue.archive import Image, pair_images, read_images, read_imu_epochs, registered_depth
import json


def image(cap, t, gen=1):
    return Image(cap, gen, t, t*1e-6+.001, t*1e-6)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def imu_rows(self, each):
        path = self.root/"imu.csv"
        text = "kind,provider_generation,camera_generation,device_us,capture_monotonic_s,x,y,z,clock_source\n"
        for t, gen, provider, source in each:
            for k in ("accel", "gyro"):
                text += f"{k},{provider},{gen},{t},{t*1e-6},0,0,0,{source}\n"
        path.write_text(text, encoding="utf-8")
        return read_imu_epochs(path, 17500)

    def test_generation_and_clock_sources(self):
        epochs, counts, changes = self.imu_rows([(100,1,1,"global"),(10100,1,1,"system"),
                                                 (20100,1,1,"global"),(30100,2,1,"global")])
        out = pair_images([image(1,300),image(2,18000),image(3,25000)],epochs,200000)
        self.assertEqual(counts,{"accel":4,"gyro":4})
        self.assertEqual(changes,{"accel":2,"gyro":2})
        self.assertEqual(out["bracketed_frames"],2)
        self.assertEqual([s["frames"] for s in out["segments"]],[2])
        self.assertAlmostEqual(out["host_residual_ms"]["gyro"]["p95"],1)

    def test_no_interpolation_across_gap_or_provider(self):
        epochs, _, _ = self.imu_rows([(100,1,1,"global"),(10100,1,1,"global"),
                                     (40100,1,1,"global"),(50100,1,1,"global"),
                                     (60100,1,2,"global"),(70100,1,2,"global")])
        ims = [image(i,t) for i,t in enumerate([1000,25000,45000,55000,65000],1)]
        out = pair_images(ims,epochs,200000)
        self.assertEqual([s["first_capture_id"] for s in out["segments"]],[1,3,5])

    def test_overlapping_reset_epochs_are_ambiguous(self):
        epochs, _, _ = self.imu_rows([(100,1,1,"global"),(10100,1,1,"global"),
                                     (100,1,1,"global"),(10100,1,1,"global")])
        out = pair_images([image(1,1000)],epochs,200000)
        self.assertEqual(out["ambiguous_frames"],1)
        self.assertEqual(out["bracketed_frames"],0)

    def test_bad_offsets_and_truncated_or_trailing_pixels(self):
        h = "capture_frame_id,camera_generation,color_device_us,color_capture_monotonic,pair_monotonic_s,source_width,source_height,width,height,offset,bytes\n"
        def sample(offset, blob):
            (self.root/"gray_index.csv").write_text(h + f"1,1.0,100,1,1,4,2,2,1,{offset},2\n",encoding="utf-8")
            (self.root/"gray8.bin").write_bytes(blob)
            return read_images(self.root)
        self.assertEqual(sample(0,b"ab")[1],2)
        for pos, raw in [(1,b"ab"),(0,b"a"),(0,b"abc")]:
            with self.subTest(pos=pos,raw=raw), self.assertRaises(ValueError):
                sample(pos,raw)

    def test_depth_binding_dedup_and_unique_same_generation(self):
        folder = self.root/"obstacle_preview/depth_raw"
        folder.mkdir(parents=True)
        record = dict(unit="mm",encoding="uint16_png",file="depth.png",camera_binding={
            "registration":"sdk_depth_to_color"},registered_depth_source={"capture_generation":1,
                                                                        "sampled_at":0.002})
        (folder/"depth.png").touch()
        for f in ("frames.jsonl","stopped_frames.jsonl"):
            (folder/f).write_text(json.dumps(record)+"\n",encoding="utf-8")
        result = registered_depth(self.root,[image(1,2000),image(2,2000,2)])
        self.assertEqual(result["duplicate_index_rows"],1)
        self.assertEqual(result["matches"][0]["capture_id"],1)
        tied = registered_depth(self.root,[image(1,2000),image(2,2000)])
        self.assertEqual(tied["matched_frames"],0)
        self.assertEqual(tied["ambiguous_depth_samples"],1)
