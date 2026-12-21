import taichi as ti
import numpy as np
from solver.math_solver.diff_operator import Diff_Operator


class Voronoi_Position_Corrected(Diff_Operator):
    def __init__(self, particle_system,density_0,voronoi_viscosity):
        Diff_Operator.__init__(self,particle_system,density_0)
        self.voronoi_viscosity=voronoi_viscosity
        self.last_maximum_velocity = ti.field(float, shape=())
        self.last_maximum_velocity[None]=1000000.0

    @ti.kernel
    def Boundary_Correct(self,judge_map:ti.template()):
        for I in ti.grouped(self.ps.x):
            if(self.ps.is_dynamic[I]==self.ps.material_fluid):
                for i in range(self.ps.dim):
                    out_of_boundary,norm_direction,move_length=judge_map(self.ps.x[I])

                    if(out_of_boundary):
                        self.ps.x[I]+=norm_direction*(move_length*1.01)
                        self.ps.v[I]-=self.ps.v[I].dot(norm_direction)*norm_direction
                    else:
                        break

    def Voronoi_correct_position(self,method,position_correction_method):
        print("begin to correct position, use method:",position_correction_method+1)
        if(not (position_correction_method==0 or position_correction_method==2)):
            raise Exception("For position correction, only method 1 and 3 is allowed, not method",position_correction_method+1)
        # reuse CG_tem1 and CG_tem2 here
        only_element=position_correction_method+1
        self.scalar_multiply(1,self.ps.vor_center,self.ps.Voronoi_tem1,only_element)
        self.scalar_multiply(0,self.ps.x,self.ps.Voronoi_tem2,only_element)
        self.add(self.ps.Voronoi_tem1,self.ps.Voronoi_tem2,self.ps.Voronoi_tem1,only_element)
        # first correct velocity
        self.assign(self.ps.Voronoi_tem1,self.ps.x,only_element)

    @ti.kernel
    def calculate_new_velocity(self,new_x:ti.template()):
        for I in ti.grouped(self.ps.x):
            if(self.ps.is_dynamic[I]==self.ps.material_fluid):
                for k in range(self.ps.dim):
                    for j in range(self.ps.dim):
                        self.ps.v[I][k]+=self.ps.dv[I][k,j]*(new_x[I][j]-self.ps.x[I][j])

    def calculate_Voronoi_viscosity(self):
        # first calculate info
        if(self.ps.dim==2):
            self._Voronoi_calculate_Delauny()
        else:
            raise NotImplementedError
        self.calculate_Voronoi_viscosity_kernel()

    @ti.kernel
    def calculate_Voronoi_viscosity_kernel(self):
        for I in ti.grouped(self.ps.x):
            edge_number=self.ps.vor_point_edge_number[I]
            viscosity_force=ti.Vector([0.0,0.0])
            for i in range(edge_number):
                viscosity_force+=self.voronoi_viscosity*ti.Vector([self.ps.vor_dia_x[I][i],self.ps.vor_dia_y[I][i]])*self.ps.vor_Via[I][i]/self.ps.vor_regions_volume[I]
            self.ps.acceleration[I]+=10000*viscosity_force

    def detect_boundary_fluid(self,edge_number:int):
        self._detect_boundary_fluid_kernel(edge_number)
#######################################
##  Not callalble
#######################################
    @ti.kernel
    def _detect_boundary_fluid_kernel(self,edge_number:int):
        self.ps.boundary_point_detect.fill(0)
        self.ps.outer_point_detect.fill(1)
        for I in ti.grouped(self.ps.vor_edge_position):
            self._detect_boundary_fluid_func(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.boundary_point_detect,
                self.ps.outer_point_detect
            )

    @ti.func
    def _detect_boundary_fluid_func(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        boundary:ti.template(),
        outer_point:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if((p1!=0 or p2!=0)):
                p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                p_fluid_fluid,q_fluid_fluid=self.ps.fluid_fluid_interface(p1,p2)
                if(p_air_fluid!=-1 and q_air_fluid!=-1):
                    boundary[q_air_fluid]=1
                if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                    outer_point[p_fluid_fluid]=0
                    outer_point[q_fluid_fluid]=0
