"""Bounded diagnostic snapshots; the executor never reads this queue or writer."""
import json
from pathlib import Path
from queue import Queue, Empty, Full
import threading
import cv2
import numpy as np


class SnapshotWriter:
    def __init__(self, root):
        self.root = Path(root)
        self.queue = Queue(maxsize=2)
        self.stop = threading.Event()
        self.last_stamp = -float("inf")
        self.dropped = self.saved = 0
        self.error = None
        self.thread = None

    def start(self):
        self.root.mkdir(parents=True,exist_ok=False)
        self.thread = threading.Thread(target=self._run,name="attue-scene-archive",daemon=True)
        self.thread.start()

    def submit(self, packet, observation):
        if self.error or packet.depth_exposure_s-self.last_stamp < .20:
            return
        try:
            self.queue.put_nowait((packet, observation))
            self.last_stamp = packet.depth_exposure_s
        except Full:
            self.dropped += 1

    def _run(self):
        try:
            with (self.root/"index.jsonl").open("x",encoding="utf-8") as index:
                while not self.stop.is_set() or not self.queue.empty():
                    try:
                        pkt, obs = self.queue.get(timeout=.1)
                    except Empty:
                        continue
                    key = f"{pkt.camera_generation}-{pkt.cap}"
                    gray = pkt.image if pkt.image.ndim==2 else cv2.cvtColor(pkt.image,cv2.COLOR_BGR2GRAY)
                    for suffix, image in (("gray",gray),("depth-mm",pkt.depth_mm)):
                        if not cv2.imwrite(str(self.root/f"{key}-{suffix}.png"),image):
                            raise OSError("failed to write "+key)
                    layers = dict(current=obs.grid, static=obs.static, dynamic=obs.dynamic)
                    edges = getattr(pkt, "person_edge_evidence", None)
                    if edges is not None:
                        layers.update(person_edge_cells=edges.cells, person_edge_xyz=edges.points)
                    np.savez_compressed(self.root/f"{key}-cells.npz", **layers)
                    row = dict(key=key,cap=pkt.cap,camera_generation=pkt.camera_generation,
                               color_exposure_s=pkt.color_exposure_s,depth_exposure_s=pkt.depth_exposure_s,
                               epoch=obs.epoch,pose=obs.pose,quality=obs.quality,binding=pkt.binding,
                               person_boxes=(None if pkt.person_boxes is None else
                                             [[float(x) for x in box] for box in pkt.person_boxes]),
                               origin=obs.origin,resolution=obs.resolution)
                    index.write(json.dumps(row,ensure_ascii=False)+"\n")
                    index.flush()
                    self.saved += 1
        except Exception as exc:
            self.error = str(exc)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(3.)

