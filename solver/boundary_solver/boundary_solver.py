import taichi as ti
import numpy as np
from solver.math_solver.diff_operator import Diff_Operator


@ti.data_oriented
class Boundary_Treat_Solver(Diff_Operator):
    def __init__(self, particle_system,density_0,dt):
        Diff_Operator.__init__(self,particle_system,density_0)

    def boundary_treat(self,method=0):
        if(method==0):
            self.simple_boundary()

    @ti.kernel
    def simple_boundary(self):
        pass
