import taichi as ti
import numpy as np
from solver.math_solver.diff_operator import Diff_Operator
@ti.data_oriented
class Fluid_Force_Base(Diff_Operator):
    def __init__(
            self,
            particle_system,
            density_0,
            surface_tension,
            viscosity
        ):
        Diff_Operator.__init__(self,particle_system,density_0)
        self.surface_tension=surface_tension
        self.viscosity=viscosity
        self.g = ti.Vector([0.0, 0.0, -9.81])
        if self.ps.dim == 2:
            self.g = ti.Vector([0.0, -9.81])
        self.g = np.array(self.ps.cfg.get_cfg("gravitation"))
