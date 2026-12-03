import base64
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from attue.live_pointcloud import LivePointCloud
from attue import pointcloud_report as report


def read_page(page):
    data = page.read_text().split("const report = ", 1)[1]
    return json.JSONDecoder().raw_decode(data)[0]


def simulate_recording(run, frames, *, points=None):
    run.mkdir()
    # Exercise the real recorder, frame changes, pose flush and close without a device.
    writer = LivePointCloud(run/"pointcloud", {}, frame_interval_s=0.)
    if points is None:
        points = [[1., .3, 1.], [2., 1., 1.3]]
    with patch("attue.live_pointcloud._points", return_value=np.asarray(points, dtype=float)):
        writer.start()
        for cap, stamp, gen, x, y, yaw in frames:
            pkt = SimpleNamespace(camera_generation=gen, cap=cap, depth_exposure_s=stamp, person_boxes=[])
            assert writer.submit(pkt, pose=(x,y,yaw), epoch=(gen,0))
            assert writer.wait_idle()
        assert writer.close()


def ply_content(path):
    header, raw = path.read_bytes().split(b'end_header\n',1)
    dtype = np.dtype([('xyz','<f4',3),('rgb','u1',3),('component','<u4')])
    return header.decode(),np.frombuffer(raw,dtype)


def test_run_vehicle_poses_and_cloud_survive_without_scene_archive(tmp_path):
    run = tmp_path/"run_a"
    simulate_recording(run, [(3, 1., 1, 2., 3., np.pi/2), (5, 1.4, 1, 2., 3.5, np.pi/2),
                             (9, 1.8, 1, 1.9, 4., np.pi/2+.2)])
    page = report.generate_report(run, mount={"camera_height_m":.93})
    doc = read_page(page)
    segment, = doc["segments"]
    np.testing.assert_allclose(segment["poses"], [[0,0,0,3],[.5,0,0,5],[1,.1,.2,9]], atol=1e-7)
    assert doc["run"] == run.name and "vehicleMesh" in doc
    xyz = np.frombuffer(base64.b64decode(segment["points"]),"<f4").reshape(-1,3)
    h, rows = ply_content(page.with_name(report.PLY))
    assert f'element vertex {len(xyz)}' in h
    np.testing.assert_array_equal(xyz,rows['xyz'])
    original = page.read_bytes()
    assert report.generate_report(run,mount={"camera_height_m":.93}).read_bytes() == original


def test_unrelated_segments_are_reversible_in_whole_ply(tmp_path):
    run = tmp_path/"run_split"
    simulate_recording(run, [(1, 1., 1, 1., 2., 0.), (1, 3., 2, 9., 7., 1.)])
    page = report.generate_report(run)
    groups = read_page(page)["segments"]
    h, rows = ply_content(page.with_name(report.PLY))
    assert "DISCONNECTED" in h and len(groups) == 2
    for i, part in enumerate(groups,1):
        measured = np.frombuffer(base64.b64decode(part["points"]),"<f4").reshape(-1,3)
        actual = rows[rows['component']==i]['xyz']
        np.testing.assert_allclose(actual-[part['displayOffsetX'],0,0],measured,atol=2e-6)
        assert page.with_name(part["file"]).exists()
    assert groups[1]['poses'][0] == [0.,0.,0.,1]


def test_connected_segments_transform_cloud_and_vehicle_together(tmp_path):
    run = tmp_path/"run_link"
    simulate_recording(run, [(3, 1., 1, 0., 0., 0.), (7, 2., 2, 0., 0., 0.)])
    with patch('attue.cloud_report_alignment.link_segments',return_value=(1.,2.,np.pi/2)):
        page = report.generate_report(run, mount={'camera_height_m':.93})
    group, = read_page(page)["segments"]
    xyz = np.frombuffer(base64.b64decode(group['points']),'<f4').reshape(-1,3)
    np.testing.assert_allclose(xyz[2:], [[.7,3,1],[0,4,1.3]],atol=1e-6)
    np.testing.assert_allclose(group["poses"][-1],[1.,2.,np.pi/2,7])
    assert group["breaks"] == [1]


def test_older_run_without_track_and_initial_exposure_scene(tmp_path):
    run = tmp_path/"run_old"
    simulate_recording(run, [(1,1.,1,2.,0.,0.), (2,1.2,1,3.,0.,0.), (3,1.4,1,4.,0.,0.)])
    cloud = run/'pointcloud'
    (cloud/'axle_poses.jsonl').unlink()
    s = json.loads((cloud/'status.json').read_text())
    del s['segments'][0]['first_epoch_pose']
    s.pop('max_environment_height_m', None)
    (cloud/'status.json').write_text(json.dumps(s))
    # Simulate a pre-filter archive that contains a measured 2 m endpoint.
    ply = cloud/s['segments'][0]['file']
    header, binary = ply.read_bytes().split(b'end_header\n', 1)
    header = b''.join(line for line in header.splitlines(keepends=True)
                      if not line.startswith(b'comment environment Z'))
    xyz = np.frombuffer(binary, dtype='<f4').reshape(-1, 3).copy()
    xyz[-1, 2] = 2.
    ply.write_bytes(header + b'end_header\n' + xyz.tobytes())
    (run/'scenes').mkdir()
    (run/'scenes/index.jsonl').write_text(''.join(json.dumps(dict(cap=cap, depth_exposure_s=t,
         camera_generation=1,epoch=0,pose=[x,0.,0.]))+'\n' for cap,t,x in [(2,1.2,3.),(3,1.4,4.)]))
    page = report.generate_report(run)
    doc = read_page(page)
    g, = doc['segments']
    assert g['poses'] == [[0.,0.,0.,1],[1.,0.,0.,2],[2.,0.,0.,3]]
    assert doc.get('maxEnvironmentHeightM') is None
    _, rows = ply_content(page.with_name(report.PLY))
    assert rows['xyz'][:,2].max() == 2.


def test_empty_session_reports_no_measurements(tmp_path):
    run=tmp_path/"run_empty"
    run.mkdir()
    page=report.generate_report(run)
    doc=read_page(page)
    assert doc["segments"]==[] and "未保存" in doc['note']
    assert len(ply_content(page.with_name(report.PLY))[1])==0


def test_ceiling_only_run_retains_vehicle_and_grid_with_empty_ply(tmp_path):
    run = tmp_path/"run_ceiling"
    simulate_recording(run, [(5,1.,1,0.,0.,0.), (7,1.4,1,.2,0.,0.)],
                       points=[[2.,0.,2.]])
    scenes = run/"scenes"
    scenes.mkdir()
    scene = dict(cap=7, camera_generation=1, epoch=0, depth_exposure_s=1.4,
                 pose=[.2,0.,0.], origin=[0.,0.], resolution=.05)
    (scenes/"index.jsonl").write_text(json.dumps(scene)+"\n")
    np.savez(scenes/"1-7-cells.npz", current=np.array([[0,1]], dtype=np.int8))

    page = report.generate_report(run)
    doc = read_page(page)
    group, = doc['segments']
    assert doc['maxEnvironmentHeightM'] == 1.4 and 'vehicleMesh' in doc
    assert group['count'] == 0 and not group['points'] and not group['targets']
    assert group['poses'] == [[0.,0.,0.,5],[.2,0.,0.,7]]
    snap, = group['gridSnapshots']
    assert snap['poseIndex'] == 1
    assert np.frombuffer(base64.b64decode(snap['occupied']), '<u2').tolist() == [1]
    header, rows = ply_content(page.with_name(group['file']))
    assert 'element vertex 0' in header and len(rows) == 0


def test_ceiling_only_components_keep_above_cap_person_in_ply_and_report(tmp_path):
    run = tmp_path/"run_ceiling_person"
    simulate_recording(run, [(1,1.,1,0.,0.,0.), (5,2.,2,0.,0.,0.)],
                       points=[[2.,0.,2.]])
    head = np.array([[2.,.2,1.85]], dtype='<f4')

    def measured(_run, parts, _mount):
        parts[1]['targets'] = {2.: head}

    with patch('attue.report_target_cloud.extract_target_clouds', side_effect=measured):
        page = report.generate_report(run, mount={'camera_height_m':.93})
    empty, person = read_page(page)['segments']
    assert empty['count'] == person['count'] == 0
    assert empty['poses'][0][3] == 1 and person['poses'][0][3] == 5
    assert not empty['targets']
    sample, = person['targets']
    assert (sample['poseIndex'], sample['cap'], sample['count']) == (0,5,1)
    np.testing.assert_array_equal(
        np.frombuffer(base64.b64decode(sample['points']), '<f4').reshape(-1,3), head)
    header, rows = ply_content(page.with_name(empty['file']))
    assert 'element vertex 0' in header and len(rows) == 0
    for name, offset, component in [(person['file'],0.,1), (report.PLY,person['displayOffsetX'],2)]:
        header, rows = ply_content(page.with_name(name))
        assert 'element vertex 1' in header and rows['component'].tolist() == [component]
        np.testing.assert_array_equal(rows['rgb'], [report.TARGET_RGB])
        np.testing.assert_allclose(rows['xyz'], head + [offset,0.,0.], atol=1e-6)


def test_recorded_cells_stay_in_their_own_exposure_and_axle_frame(tmp_path):
    run = tmp_path/"run_grids"
    simulate_recording(run, [(5,1.,1,0.,0.,0.), (7,1.4,1,.2,0.,0.),
                             (5,2.,2,0.,0.,0.), (8,2.4,2,0.,0.,0.)])
    scenes = run/"scenes"
    scenes.mkdir()
    scene = dict(cap=5, camera_generation=2, epoch=0, depth_exposure_s=2.,
                 pose=[0.,0.,0.], origin=[-.5,-4.], resolution=.05)
    (scenes/"index.jsonl").write_text(json.dumps(scene)+"\n")
    # Row increases to the vehicle's left, column increases forward.
    grid = np.array([[-1,1,-1],[0,-1,0]], dtype=np.int8)
    np.savez(scenes/"2-5-cells.npz", current=grid)
    with patch('attue.cloud_report_alignment.link_segments', return_value=(1.,2.,.4)):
        group, = read_page(report.generate_report(run,mount={'camera_height_m':.93}))['segments']
    snap, = group['gridSnapshots']
    assert snap['poseIndex']==2 and group['poses'][2]==[1.,2.,.4,5]
    assert snap['cols']==3 and snap['origin']==[-.5,-4.] and snap['resolution']==.05
    assert np.frombuffer(base64.b64decode(snap['occupied']),'<u2').tolist()==[1]
    assert np.frombuffer(base64.b64decode(snap['free']),'<u2').tolist()==[3,5]


def test_target_layer_joins_by_exposure_and_follows_the_cloud_transform(tmp_path):
    run = tmp_path/"run_person"
    simulate_recording(run, [(5,1.,1,0.,0.,0.), (7,1.4,1,.2,0.,0.),
                             (5,2.,2,0.,0.,0.), (8,2.3,2,.1,0.,0.)])

    def measured(_run, parts, _mount):
        # CAP 5 was reused in a new camera generation; only the latter has a person measurement.
        parts[1]["targets"] = {2.: np.array([[2.,.5,1.2],[2.1,.5,1.4]], dtype='<f4')}

    with patch('attue.report_target_cloud.extract_target_clouds',side_effect=measured), \
         patch('attue.cloud_report_alignment.link_segments',return_value=(1.,2.,np.pi/2)):
        page = report.generate_report(run,mount={'camera_height_m':.93})
    group, = read_page(page)["segments"]
    sample, = group['targets']
    assert (sample['cap'], sample['poseIndex'], sample['count']) == (5, 2, 2)
    xyz = np.frombuffer(base64.b64decode(sample['points']),"<f4").reshape(-1,3)
    np.testing.assert_allclose(xyz,[[.5,4.,1.2],[.5,4.1,1.4]],atol=1e-6)
    _, rows = ply_content(page.with_name(report.PLY))
    pink = (rows['rgb'] == [255,20,147]).all(axis=1)
    assert pink.sum()==2 and (~pink).sum()==group['count']
    np.testing.assert_array_equal(xyz,rows['xyz'][pink])


def test_target_layer_uses_same_component_offset_and_colored_download(tmp_path):
    run = tmp_path/"run_split_person"
    simulate_recording(run, [(1,1.,1,0.,0.,0.),(2,2.,2,0.,0.,0.)])

    def measured(_run, parts, _mount):
        parts[1]['targets']={2.: np.array([[-.75,.4,1.2]],dtype='<f4')}

    raw=(run/'pointcloud/segment-0002.ply').read_bytes()
    with patch('attue.report_target_cloud.extract_target_clouds',side_effect=measured):
        page = report.generate_report(run,mount={'camera_height_m':.93})
    a,b = read_page(page)['segments']
    assert not a['targets'] and b['file']!='segment-0002.ply'
    local=ply_content(page.with_name(b['file']))[1]
    local_pink=local[(local['rgb']==report.TARGET_RGB).all(axis=1)]
    np.testing.assert_allclose(local_pink['xyz'],[[-.75,.4,1.2]])
    whole=ply_content(page.with_name(report.PLY))[1]
    pink=whole[(whole['rgb']==report.TARGET_RGB).all(axis=1)]
    np.testing.assert_allclose(pink['xyz'],local_pink['xyz']+[b['displayOffsetX'],0,0],atol=1e-6)
    assert pink['component'].tolist()==[2]
    assert (run/'pointcloud/segment-0002.ply').read_bytes()==raw
