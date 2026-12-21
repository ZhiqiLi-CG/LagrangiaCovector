import taichi as ti
import numpy as np
from solver.force_solver.different_fluid_force_scheme.fluid_force_base import Fluid_Force_Base

@ti.data_oriented
class Voronoi2_Fluid_Force(Fluid_Force_Base):
    def __init__(
            self,
            particle_system,
            density_0,
            surface_tension,
            viscosity
        ):
        Fluid_Force_Base.__init__(self,particle_system,density_0,surface_tension,viscosity)

    def Voronoi2_compute_fluid_non_pressure_forces(self):
        print("1")
        self.Voronoi2_compute_fluid_non_pressure_forces_kernel()

        self.ps.norm.fill(0)
        print("2")
        self._Voronoi2_compute_fluid_air_norm_kernel(self.ps.edge_number[None],self.ps.norm)
        print("3")
        self.normalize(self.ps.norm,0)
        print("4")
        self.ps.curvature.fill(0)
        self._Voronoi2_compute_fluid_air_curvauture_kernel(self.ps.edge_number[None],self.ps.norm,self.ps.curvature)
        print("5")

    @ti.kernel
    def Voronoi2_compute_fluid_non_pressure_forces_kernel(self):
        for p_i in ti.grouped(self.ps.x):
            if self.ps.is_dynamic[p_i]==self.ps.material_static_solid:
                self.ps.acceleration[p_i].fill(0.0)
                continue

            # Add body force
            d_v = ti.Vector(self.g)
            self.ps.acceleration[p_i] = d_v

            if self.ps.is_dynamic[p_i] == self.ps.material_fluid:
                pass

##############################################
#####   Surface Tension uncallable ##########
############################################

################### calculate norm ######################################
    @ti.kernel
    def _Voronoi2_compute_fluid_air_norm_kernel(
        self,
        edge_number:int,
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi2_compute_fluid_air_norm_func(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_area,
                result_data
            )

    @ti.func
    def _Voronoi2_compute_fluid_air_norm_func(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_area:ti.template(),
        norm:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if((p1!=0 or p2!=0)):
                p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                if(p_air_fluid!=-1 and q_air_fluid!=-1):
                    Aij=edge_area[edge_index]
                    lij=(points[p_air_fluid]-points[q_air_fluid]).norm()
                    dist=(points[p_air_fluid]-points[q_air_fluid])
                    if(lij>1e-10):
                        norm[p_air_fluid]+=-Aij*dist/lij
                        norm[q_air_fluid]+=Aij*dist/lij

################### calculate Negative curvature ##########################
    @ti.kernel
    def _Voronoi2_compute_fluid_air_curvauture_kernel(
        self,
        edge_number:int,
        raw_data:ti.template(),
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi2_compute_fluid_air_curvauture_func(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_center,
                self.ps.vor_edge_area,
                raw_data,
                result_data
            )

    @ti.func
    def _Voronoi2_compute_fluid_air_curvauture_func(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_center:ti.template(),
        edge_area:ti.template(),
        value_src:ti.template(),
        neg_div_dist:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if((p1!=0 or p2!=0)):
                p_fluid_fluid,q_fluid_fluid=self.ps.fluid_fluid_interface(p1,p2)
                p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                p_air_air,q_air_air=self.ps.air_air_interface(p1,p2)
                if((p_fluid_fluid!=-1 and q_fluid_fluid!=-1) or
                   (p_air_fluid!=-1 and q_air_fluid!=-1) or
                   (p_air_air!=-1 and q_air_air!=-1)
                   ):
                    Aij=edge_area[edge_index]
                    V1=self.ps.vor_regions_volume[p1]
                    V2=self.ps.vor_regions_volume[p2]
                    dist=points[p2]-points[p1]
                    if(dist.norm()>1e-10):
                        dist=dist/dist.norm()
                    else:
                        dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                    neg_div_dist[p1]+=-Aij*0.5*dist.dot(value_src[p2]-value_src[p1])
                    neg_div_dist[p2]+=-Aij*0.5*(-dist).dot(value_src[p1]-value_src[p2])
