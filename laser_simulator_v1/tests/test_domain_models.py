import unittest
from dataclasses import fields
from design.models import EngravingDesign
from geometry.models import ValidationResult
from jobs.models import EngravingJob
from workpiece.models import Workpiece

class DomainModelTests(unittest.TestCase):
    def test_domain_models_can_be_created_without_gui_dependencies(self):
        workpiece = Workpiece("frame-1", "hinh_chu_nhat")
        design = EngravingDesign("design-1", "sample")
        job = EngravingJob("job-1", workpiece, design, speed_mm_s=20, power_percent=25)
        result = ValidationResult(True)
        self.assertIs(job.workpiece, workpiece)
        self.assertIs(job.design, design)
        self.assertTrue(result.valid)
        self.assertGreaterEqual(
            {field.name for field in fields(Workpiece)}, {"instance_id", "class_name"}
        )

