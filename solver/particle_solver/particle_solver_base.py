import taichi as ti
import numpy as np

from solver.divergence_free_solver.divergence_free_solver import Divergece_Free
from solver.force_solver.fluid_force_solver import Fluid_Force_Solver
from solver.advection_solver.flow_map_calculation import Flow_Map_Calculation
from solver.position_correct_solver.voronoi_position_corrected import Voronoi_Position_Corrected
from solver.boundary_solver.boundary_solver import Boundary_Treat_Solver

class Particle_Solver_Base(Divergece_Free,Fluid_Force_Solver,Flow_Map_Calculation,Boundary_Treat_Solver,Voronoi_Position_Corrected):
    def __init__(self, particle_system,solver_sub_type,position_corrected_type,testCase):
        self.ps=particle_system
        self.solver_sub_type=solver_sub_type
        self.position_corrected_type=position_corrected_type
        self.testCase=testCase
        self.density_0 = 1000.0  # reference density
        self.density_0 = self.ps.cfg.get_cfg("density0")
        self.density_0=1003.44

        self.lax=1
        self.cfl=self.ps.cfl

        self.surface_tension = 0.01
        self.viscosity=0.05

        self.max_v_norm = ti.field(float, shape=())
        self.dt = ti.field(float, shape=())
        self.num_step = ti.field(int, shape=())
        self.num_step[None]=1
        self.save_dt = ti.field(float, shape=())
        self.dt[None] = self.ps.cfg.get_cfg("timeStepSize")
        self.save_dt[None] = self.dt[None]
        voronoi_viscosity=1e2

        Divergece_Free.__init__(self,particle_system,self.density_0,self.dt,self.lax,1e-7)
        Fluid_Force_Solver.__init__(self,particle_system,self.density_0,self.surface_tension,self.viscosity)
        Flow_Map_Calculation.__init__(self, particle_system,self.density_0,self.dt)
        Boundary_Treat_Solver.__init__(self, particle_system,self.density_0,self.dt)
        Voronoi_Position_Corrected.__init__(self,particle_system,self.density_0,voronoi_viscosity)
        if(testCase==1):
            self.divergence_free_add_noise(0.00,10)

        self.frame_index=0

    @ti.kernel
    def remove_particle(self):
        for I in ti.grouped(self.ps.x):
            if(self.ps.remove_dynamic_particle_map(self.ps.x[I],self.ps.object_id[I])==1):
                self.ps.is_dynamic[I]=self.ps.material_air
            if(self.ps.x[I].norm()>100):
                self.ps.is_dynamic[I]=self.ps.material_air

    def update_cfl(self):
        only_element=1 # only_element=1 means only calculate fluid
        self.max_vector(self.ps.v,only_element,self.max_v_norm)
        self.dt[None]=self.save_dt[None]
        self.num_step[None]=1
        cfl_dt=-1
        if(self.max_v_norm[None]>1e-12):
            cfl_dt=self.cfl*self.ps.particle_diameter/self.max_v_norm[None]
            tem=min(self.dt[None],cfl_dt)
            num_step=int(self.dt[None]/tem)+1
            self.num_step[None]=num_step
            self.dt[None]=self.dt[None]/num_step
        print(self.ps.particle_diameter,self.max_v_norm[None],"real dt:",self.dt[None],"cfl dt",cfl_dt,"setting dt",self.save_dt[None])


    @ti.func
    def simulate_collisions(self, p_i, vec):
        # Collision factor, assume roughly (1-c_f)*velocity loss after collision
        c_f = 0.5
        self.ps.v[p_i] -= (
            1.0 + c_f) * self.ps.v[p_i].dot(vec) * vec
        self.ps.acc_v[p_i] -= (
            1.0 + c_f) * self.ps.acc_v[p_i].dot(vec) * vec

    @ti.kernel
    def enforce_boundary_2D(self, particle_type:int):
        for p_i in ti.grouped(self.ps.x):
            if self.ps.is_dynamic[p_i] == particle_type and self.ps.is_dynamic[p_i]:
                pos = self.ps.x[p_i]
                collision_normal = ti.Vector([0.0, 0.0])
                if pos[0] > self.ps.domain_size[0] - self.ps.padding:
                    collision_normal[0] += 1.0
                    self.ps.x[p_i][0] = self.ps.domain_size[0] - self.ps.padding
                if pos[0] <= self.ps.padding:
                    collision_normal[0] += -1.0
                    self.ps.x[p_i][0] = self.ps.padding

                if pos[1] > self.ps.domain_size[1] - self.ps.padding:
                    collision_normal[1] += 1.0
                    self.ps.x[p_i][1] = self.ps.domain_size[1] - self.ps.padding
                if pos[1] <= self.ps.padding:
                    collision_normal[1] += -1.0
                    self.ps.x[p_i][1] = self.ps.padding
                collision_normal_length = collision_normal.norm()
                if collision_normal_length > 1e-6:
                    self.simulate_collisions(
                            p_i, collision_normal / collision_normal_length)

    @ti.kernel
    def enforce_boundary_3D(self, particle_type:int):
        for p_i in ti.grouped(self.ps.x):
            if self.ps.is_dynamic[p_i] == particle_type and self.ps.is_dynamic[p_i]:
                pos = self.ps.x[p_i]
                collision_normal = ti.Vector([0.0, 0.0, 0.0])
                if pos[0] > self.ps.domain_size[0] - self.ps.padding:
                    collision_normal[0] += 1.0
                    self.ps.x[p_i][0] = self.ps.domain_size[0] - self.ps.padding
                if pos[0] <= self.ps.padding:
                    collision_normal[0] += -1.0
                    self.ps.x[p_i][0] = self.ps.padding

                if pos[1] > self.ps.domain_size[1] - self.ps.padding:
                    collision_normal[1] += 1.0
                    self.ps.x[p_i][1] = self.ps.domain_size[1] - self.ps.padding
                if pos[1] <= self.ps.padding:
                    collision_normal[1] += -1.0
                    self.ps.x[p_i][1] = self.ps.padding

                if pos[2] > self.ps.domain_size[2] - self.ps.padding:
                    collision_normal[2] += 1.0
                    self.ps.x[p_i][2] = self.ps.domain_size[2] - self.ps.padding
                if pos[2] <= self.ps.padding:
                    collision_normal[2] += -1.0
                    self.ps.x[p_i][2] = self.ps.padding

                collision_normal_length = collision_normal.norm()
                if collision_normal_length > 1e-6:
                    self.simulate_collisions(
                            p_i, collision_normal / collision_normal_length)
    @ti.kernel
    def predict_velocity(self):
        # compute new velocities only considering non-pressure forces
        for p_i in ti.grouped(self.ps.x):
            if self.ps.is_dynamic[p_i] == self.ps.material_fluid:
                if(self.ps.boundary_set_manual==0 or (
                        self.ps.boundary_set_manual==1 and
                        self.ps.boundary_set_manual_map(self.ps.x[p_i])==0
                    )):
                    self.ps.long_v[p_i] += self.dt[None] * self.ps.acceleration[p_i]
                    self.ps.acc_v[p_i] += self.dt[None] * self.ps.acceleration[p_i]
                    self.ps.v[p_i] += self.dt[None] * self.ps.acceleration[p_i]
                    set_manual,vel=self.ps.fluid_velocity_manual_map(self.ps.x[p_i],self.ps.object_id[p_i],self.ps.total_time[None])
                    if(set_manual):
                        self.ps.v[p_i]=vel
                else:
                    self.ps.long_v[p_i] = ti.Vector([0.0 for i in range(self.ps.dim)])
                    self.ps.acc_v[p_i] = ti.Vector([0.0 for i in range(self.ps.dim)])
                    self.ps.v[p_i] =ti.Vector([0.0 for i in range(self.ps.dim)])
            elif self.ps.is_dynamic[p_i] == self.ps.material_solid:
                self.ps.v[p_i]=self.ps.solid_move_velocity_map(self.ps.x[p_i],self.ps.total_time[None],self.ps.object_id[p_i])
            elif self.ps.is_dynamic[p_i] == self.ps.material_static_solid:
                self.ps.v[p_i]=ti.Vector([0.0 for i in range(self.ps.dim)])

    def initialize(self):
        self.ps.free_surface_sampling_and_initialize(self.ps.free_surface_inner,self.ps.free_surface_thickness,reset_air_particle=True)

    def substep1(self):
        pass

    def substep2(self):
        pass

    def step(self):
        self.update_cfl()
        self.frame_index+=1
        for i in range(self.num_step[None]):
            print(f"substep:{i},total_substep:{self.num_step[None]};total_time:{self.save_dt[None]},step_time:{self.dt[None]}")
            self.substep1()
            if(self.frame_index%1==0):
                self.ps.free_surface_sampling_and_initialize(self.ps.free_surface_inner,self.ps.free_surface_thickness,reset_air_particle=True)
            else:
                self.ps.free_surface_sampling_and_initialize(self.ps.free_surface_inner,self.ps.free_surface_thickness,reset_air_particle=False)
            self.substep2()
