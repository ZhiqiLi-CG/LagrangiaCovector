import taichi as ti
import numpy as np

from solver.particle_solver.particle_solver_base import Particle_Solver_Base

class Covector_Particle_Solver(Particle_Solver_Base):
    def __init__(self, particle_system,solver_sub_type,flowmap_calculation,position_corrected_type,testCase):
        Particle_Solver_Base.__init__(self,particle_system,solver_sub_type,position_corrected_type,testCase)
        self.reset_step=0
        self.reset_max_step=self.ps.reset_max_step
        self.flowmap_calculation=flowmap_calculation
        self.select_surface_coupling=self.ps.select_surface_coupling

        # pre-calculation for the first update
        self.first_time_set_voronoi=False
        print("Note, flowmap_length is ",self.reset_max_step)
        print("surface coupling method is ",self.select_surface_coupling)
        if(not self.first_time_set_voronoi):
            print("now reset the flowmap")
            self.pre_calculation(3)
            self.first_time_set_voronoi=True
            self.reset_step=0
            self.reset_dPsi(self.flowmap_calculation,4,self.dt)
            self.calculate_curl(4)

    @ti.kernel
    def advect(self):
        # Update position
        for p_i in ti.grouped(self.ps.x):
            if self.ps.is_dynamic[p_i]==self.ps.material_fluid:
                self.ps.x[p_i] += self.dt[None] * self.ps.v[p_i]
            elif self.ps.is_dynamic[p_i]==self.ps.material_air and self.ps.points_near_index[p_i]!=-1:
                self.ps.x[p_i] += self.dt[None] * self.ps.v[self.ps.points_near_index[p_i]]
            elif(self.ps.is_dynamic[p_i]==self.ps.material_static_solid):
                for i in range(self.ps.dim):
                    self.ps.v[p_i][i]=0.0
                    self.ps.acc_v[p_i][i]=0.0
            elif(self.ps.is_dynamic[p_i]==self.ps.material_solid):
                self.ps.x[p_i] += self.dt[None] * self.ps.v[p_i]

    def test_divergence_free_substep(self):
        self.pre_calculation(self.solver_sub_type)
        self.velocity_divergence_free_solve(self.solver_sub_type,all_method_type=1,test=True)

    def running_substep1(self):
        self.ps.total_time[None]+=self.dt[None]
        # advect and update geometry
        if(self.reset_step>=self.reset_max_step):
            print("now reset the flowmap")
            self.reset_step=0
            self.reset_dPsi(self.flowmap_calculation,4,self.dt)
        self.advect()
        self.Boundary_Correct(self.ps.boundary_correction_map)
        self.remove_particle()

    def running_substep2(self):
        self.pre_calculation(3)
        self.near_free_surface_fluid_marker(self.ps.surface_thick)

        # coadvect
        self.assign(self.ps.v,self.ps.tem_v,1)
        self.calculate_vector_gradient(4,self.ps.v,self.ps.dv,False,5)

        self.update_dPsi(self.flowmap_calculation,4,self.dt)
        self.covector_advect(self.dt,self.ps.surface_thick)

        # add this time acceleration
        self.compute_fluid_non_pressure_forces(3)
        if(self.position_corrected_type==1):
            if(self.solver_sub_type==4 or self.solver_sub_type==3):
                self.calculate_Voronoi_viscosity()
        self.predict_velocity()
        self.ps.update_boundary_corner_map(self.ps.total_time[None],self.dt[None])

        # do projection
        self.reset_step+=1
        self.velocity_divergence_free_solve(4,all_method_type=1,test=False,select=self.ps.select_surface_coupling)

        self.calculate_curl(4)
        # do correction
        if(self.ps.position_corrected_type==0 or self.ps.position_corrected_type==2):
            if(self.solver_sub_type==2 or self.solver_sub_type==3 or self.solver_sub_type==4):
                self.Voronoi_correct_position(4,self.ps.position_corrected_type)


    def substep1(self):
        if(self.testCase==0):
            self.running_substep1()
        elif(self.testCase==1):
            self.test_divergence_free_substep()

    def substep2(self):
        if(self.testCase==0):
            self.running_substep2()
