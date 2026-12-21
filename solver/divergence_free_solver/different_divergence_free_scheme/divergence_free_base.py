import taichi as ti
import numpy as np
from solver.math_solver.diff_operator import Diff_Operator
from solver.basic.CG import CG_Solver

@ti.data_oriented
class Divergece_Free_Base(Diff_Operator,CG_Solver):
    def __init__(self, particle_system,density_0,dt,lax):
        Diff_Operator.__init__(self,particle_system,density_0)
        CG_Solver.__init__(self,particle_system)
        self.dt=dt
        self.lax=lax

    @ti.kernel
    def _divergence_pressure_project_v(self,divide_volume:bool):
        for I in ti.grouped(self.ps.x):
            if self.ps.is_dynamic[I] == self.ps.material_fluid:
                diff=ti.Vector([0.0 for i in range(self.ps.dim)])
                if(divide_volume):
                    diff=self.ps.pressure_grad[I]/self.ps.vor_regions_volume[I]
                else:
                    diff=self.ps.pressure_grad[I]
                if(self.ps.boundary_set_manual==0 or (
                        self.ps.boundary_set_manual==1 and
                        self.ps.boundary_set_manual_map(self.ps.x[I])==0
                    )):
                    for i in range(self.ps.dim):
                        self.ps.v[I][i]-=diff[i]
