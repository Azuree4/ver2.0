import unittest
from shapely.geometry import Polygon, LineString, MultiLineString
from geometry.safe_region import SafeRegionResult
from jobs.fit_engine import FitResult, FitStatus, FittingStrategy
from jobs.models import EngravingJob
from workpiece.models import Workpiece
from design.design_model import VectorEngravingDesign
from simulation.simulator import LaserSimulator

class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.wp=Workpiece("wp-1","hinh_chu_nhat",status="OK")
        self.design=VectorEngravingDesign("d-1","line",LineString([(0,0),(5,0)]))
        self.job=EngravingJob("job-1",self.wp,self.design,20,25)
        self.safe=SafeRegionResult("wp-1","hinh_chu_nhat",Polygon([(0,0),(10,0),(10,10),(0,10)]),(),Polygon([(0,0),(10,0),(10,10),(0,10)]),(),0,True)
        self.fit=FitResult(FitStatus.FITTED,"wp-1","d-1",geometry_mm=MultiLineString([[(2,2),(5,2)],[(7,7),(8,8)]]),position_xy_mm=(2,2),scale=1,angle_deg=0,strategy=FittingStrategy.CENTER_FIT)
    def test_paths_express_laser_state_and_order(self):
        result=LaserSimulator(300,300).simulate([self.job],{"job-1":self.fit},{"wp-1":self.safe})
        self.assertTrue(result.valid)
        self.assertEqual(result.workpiece_order,["wp-1"])
        self.assertTrue(all(s.laser_expected_on for s in result.steps if s.kind=="engrave"))
        self.assertTrue(any(s.kind=="rapid" for s in result.steps))
        self.assertTrue(all(not s.laser_expected_on for s in result.steps if s.kind=="rapid"))
    def test_invalid_fit_is_not_simulated(self):
        bad=FitResult(FitStatus.NO_VALID_PLACEMENT,"wp-1","d-1",errors=("No placement",))
        result=LaserSimulator(300,300).simulate([self.job],{"job-1":bad},{"wp-1":self.safe})
        self.assertFalse(result.valid); self.assertEqual(result.steps,[])
        self.assertIn("No placement",result.errors["wp-1"])
    def test_out_of_bounds_geometry_rejected(self):
        outside=FitResult(FitStatus.FITTED,"wp-1","d-1",geometry_mm=LineString([(2,2),(301,2)]))
        result=LaserSimulator(300,300).simulate([self.job],{"job-1":outside},{"wp-1":self.safe})
        self.assertFalse(result.valid); self.assertTrue(result.errors["wp-1"])

if __name__=="__main__": unittest.main()
