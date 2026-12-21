import taichi as ti
import numpy as np
from solver.basic.kernel import Kernel
@ti.data_oriented
class Diff_Base(Kernel):
    def __init__(self, particle_system,density_0):
        Kernel.__init__(self,particle_system)
        self.ps = particle_system
        self.density_0 = density_0

    @ti.kernel
    def _compute_divergence_velocity_test_error(self,sub_method:int)->float:
        divergence_velocity_error1 = 0.0  # avg
        divergence_velocity_error2 = 0.0  # max
        divergence_velocity_error = 0.0
        for I in ti.grouped(self.ps.x):
            if self.ps.is_dynamic[I]==self.ps.material_fluid:
                divergence_velocity_error1 += abs(self.ps.div_error[I])/self.ps.fluid_particle_num[None]
                divergence_velocity_error2 =ti.max(divergence_velocity_error2,abs(self.ps.div_error[I]))
        divergence_velocity_error=divergence_velocity_error1
        if(sub_method==1):
            divergence_velocity_error=divergence_velocity_error2
        return divergence_velocity_error

    @ti.kernel
    def _compute_density_test_error(self,offset:float,sub_method:int) -> float:
        density_error1 = 0.0
        density_error2 = 0.0
        for I in ti.grouped(self.ps.x):
            if self.ps.is_dynamic[I]==self.ps.material_fluid:
                density_error1 += abs(self.ps.density_adv[I] - offset)/ self.ps.fluid_particle_num[None]
                density_error2=ti.max(abs(self.ps.density_adv[I] - offset),density_error2)
        density_error=density_error1
        if(sub_method==1):
            density_error=density_error2
        return density_error
