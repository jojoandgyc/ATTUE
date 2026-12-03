import csv
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import cv2
except ImportError:
    np = None


@unittest.skipIf(np is None,"uses optional board NumPy and OpenCV")
class EurocExportTests(unittest.TestCase):
    def test_interpolation_no_extrapolation_and_rotation(self):
        from attue.euroc import common_imu
        data = dict(gyro=(np.array([0,10,20,30]),np.zeros((4,3))),
                    accel=(np.array([5,15,25]),np.array([[5,0,0],[15,0,0],[25,0,0]])))
        r = np.array([[0,-1,0],[1,0,0],[0,0,1]])
        t,w,a = common_imu(data,8,22,r)
        np.testing.assert_array_equal(t,[8,10,20,22])
        np.testing.assert_array_equal(a[:,1],t)
        with self.assertRaises(ValueError):
            common_imu(data,3,22,r)

    def fixture(self,root):
        folder=root/"vio_recording"
        folder.mkdir()
        w,h = 20,16
        intr = dict(fx=35,fy=35,cx=w-1,cy=h-1,width=w*2,height=h*2)
        dist = dict(k1=.01,k2=-.01,k3=0,k4=0,k5=0,k6=0,p1=0,p2=0,
                    model="BROWN_CONRADY_K6",model_id=4)
        sens = dict(valid=True,rotation=np.eye(3).ravel().tolist(),translation_mm=[-20,0,0])
        meta=dict(schema="gemini.vio.sidecar.v1",image_encoding="source[::2,::2]",nominal_hz=100,
                  camera_generation=1,imu_units={"gyro":"rad/s","accel":"m/s^2"},
                  imu_axes="SDK sensor native, before axis_map and bias",
                  rgbd_calibration=dict(calibration_valid=True,orientation_deg=0,
                                        color_intrinsics=intr,color_distortion=dist,device={"serial":"fake"}),
                  imu_to_color=dict(valid=True,serial="fake",rotation_order="row_major_3x3",
                                    translation_unit="mm",direction="source_IMU_profile_to_target_active_COLOR_profile",
                                    sensors={"accel":sens,"gyro":sens}))
        (folder/"manifest.json").write_text(json.dumps(meta))
        with (folder/"imu.csv").open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow("kind,provider_generation,camera_generation,device_us,capture_monotonic_s,x,y,z,clock_source".split(","))
            for t in range(100000,412000,10000):
                for kind in ("gyro","accel"):
                    writer.writerow([kind,1,1,t,t/1e6,0,0,1,"global"])
        with (folder/"gray_index.csv").open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow("capture_frame_id,camera_generation,color_device_us,color_capture_monotonic,pair_monotonic_s,source_width,source_height,width,height,offset,bytes".split(","))
            for i,t in enumerate((108000,150000,400000,410000)):
                writer.writerow([i+1,1,t,t/1e6,t/1e6,w*2,h*2,w,h,i*w*h,w*h])
        (folder/"gray8.bin").write_bytes(bytes(range(160))*8)
        return folder

    def test_frame_png_ns_and_rectified_calibration(self):
        from attue.euroc import export
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)
            self.fixture(path)
            out=path/"dataset"
            result=export(path,out,1,2)
            self.assertEqual(result["images"],2)
            self.assertEqual(result["distortion"],[0]*4)
            self.assertIsNone(result["camera_imu_time_offset_s"])
            self.assertAlmostEqual(result["T_cam0_from_imu0_factory"][0][3],-.02)
            png=out/"mav0/cam0/data/108000000.png"
            picture=cv2.imdecode(np.frombuffer(png.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
            self.assertEqual(list(picture.shape[::-1]),result["size"])
            with (out/"mav0/imu0/data.csv").open() as f:
                ticks=[int(r[0]) for r in list(csv.reader(f))[1:]]
            self.assertLessEqual(ticks[0],108000000)
            self.assertGreaterEqual(ticks[-1],150000000)
            self.assertEqual(ticks,sorted(set(ticks)))
            with self.assertRaises(FileExistsError):
                export(path,out,1,2)
            with self.assertRaises(ValueError):
                export(path,path/"bad",1,3)
            self.assertFalse((path/"bad").exists())

    def test_reject_wrong_calibration(self):
        from attue.euroc import export
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)
            folder=self.fixture(path)
            m=json.loads((folder/"manifest.json").read_text())
            m["imu_to_color"]["serial"]="other"
            (folder/"manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                export(path,path/"invalid",1,2)
            self.assertFalse((path/"invalid").exists())
