"""Grid representation parity, plus an optional on-board same-CAP constructor benchmark."""
import argparse
import json
import sys
import time
import unittest

import numpy as np

from attue.planner import Footprint, Grid, Pose, plan_follow


def original(cells, resolution):
    chars = np.asarray([b"?", b".", b"#"],dtype="S1")[cells+1]
    return Grid([row.tobytes().decode("ascii") for row in chars],resolution)


class NumericGridTests(unittest.TestCase):
    def test_snapshot_same_rows_and_blocked_indices_even_for_strided_data(self):
        base = np.array([[-1,1,0,0],[1,-1,0,1],[1,-1,0,-1]], dtype=np.int16)
        for cells in (base, base[:,::-1], base.T, np.zeros((3,4),np.uint8)):
            old=original(cells,.1)
            new=Grid.from_cells(cells,.1)
            self.assertEqual((old.width,old.height,old.resolution,old.rows,old.blocked),
                             (new.width,new.height,new.resolution,new.rows,new.blocked))
        grid=Grid.from_cells(base,.1)
        base[:]=0
        self.assertEqual(grid.rows[0], "?#..")
        self.assertEqual(grid.blocked[0], (0,1))

    def test_contact_geometry_and_search_order_are_unchanged(self):
        cells=np.zeros((18,24),np.int8)
        cells[1,:10]=-1
        cells[6:10,11]=1
        old,new=original(cells,.1),Grid.from_cells(cells,.1)
        for yaw in (0.,.6,1.6,-2.1):
            for x,y in ((.57,.21),(1.07,.75),(.05,.04),(1.4,.6)):
                args=(x,y,yaw,.16,.11)
                self.assertEqual(list(old.box_contacts(*args)),list(new.box_contacts(*args)))
        args=(Pose(.5,.8,0.),(1.9,.8),Footprint(.12,.1,.14))
        a=plan_follow(old,*args,standoff=.55,max_expansions=200)
        self.assertEqual(a,plan_follow(new,*args,standoff=.55,max_expansions=200))

    def test_invalid_values_are_rejected_before_cast(self):
        for bad in (np.array([[255]],np.uint8),np.array([[256]],np.int64),
                    [[.4]],[[np.nan]],np.zeros((2,0)),np.zeros(4),[["#"]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Grid.from_cells(bad,.05)
        for r in (0.,-.1,np.inf,np.nan):
            with self.assertRaises(ValueError):
                Grid.from_cells([[0]],r)
        self.assertEqual(Grid.from_cells([[-1.,0.,1.]],.05).rows,("?.#",))


def benchmark(path,cap,n):
    with np.load(path,allow_pickle=False) as archive:
        where=np.flatnonzero(archive["capture_id"]==cap)
        if len(where)!=1: raise ValueError("CAP must identify exactly one grid")
        cells=archive["grid"][where.item()]
        res=float(archive["resolution"])
    old,new=original(cells,res),Grid.from_cells(cells,res)
    if old.rows!=new.rows or old.blocked!=new.blocked: raise AssertionError("grid mismatch")
    fns=(original,Grid.from_cells)
    times=[[],[]]
    for i in range(n+20):
        for k in (i%2,1-i%2):
            start=time.perf_counter_ns()
            grid=fns[k](cells,res)
            elapsed=time.perf_counter_ns()-start
            del grid
            if i>=20: times[k].append(elapsed*1e-6)
    return dict(cap=cap,shape=list(cells.shape),blocked_cells=int(np.count_nonzero(cells)),samples_each=n,
                construction_only=True,
                p50_p95_ms={label:np.percentile(values,[50,95]).tolist() for label,values in zip(("text","numeric"),times)})


if __name__=="__main__" and "--benchmark" in sys.argv:
    cli=argparse.ArgumentParser()
    cli.add_argument("--benchmark",required=True);cli.add_argument("--cap",type=int,default=1851)
    cli.add_argument("--n",type=int,default=501)
    a=cli.parse_args()
    print(json.dumps(benchmark(a.benchmark,a.cap,a.n)))
elif __name__=="__main__":
    unittest.main()

