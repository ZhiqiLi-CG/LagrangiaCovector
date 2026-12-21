import taichi as ti
import numpy as np
from solver.basic.kernel import Kernel
from scipy.spatial import Voronoi
from scipy.spatial import KDTree
from solver.math_solver.different_diff_scheme.voronoi_diff_base import Voronoi_Diff_Base
@ti.data_oriented
class Voronoi2_Diff_Operator(Voronoi_Diff_Base):
    def __init__(self, particle_system,density_0):
        Voronoi_Diff_Base.__init__(self,particle_system,density_0)
########################################################
### info
#########################################################
    def Voronoi2_pre_calculation(self):
        self._Voronoi_calculate_info()

#######################################################
### diff operator
######################################################
    def Voronoi2_calculate_vector_divergence(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=1):
        # vector divergence is used for Laplace calculation, so it is
        result_data.fill(0)
        self._Voronoi2_calculate_vector_divergence_kernel(boundary_type,self.ps.edge_number[None],raw_data,result_data)
    def Voronoi2_calculate_scalar_gradient(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool, boundary_type=2):
        result_data.fill(0)
        self._Voronoi2_calculate_scalar_gradient_kernel(boundary_type,self.ps.edge_number[None],raw_data,result_data)

    def Voronoi2_calculate_matrix_divergence(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=5):
        result_data.fill(0)
        self._Voronoi2_calculate_matrix_divergence_kernel(boundary_type,self.ps.edge_number[None],raw_data,result_data)

    def Voronoi2_calculate_vector_gradient(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=3):
        result_data.fill(0)
        for k in range(self.ps.dim):
            self._Voronoi2_calculate_vector_gradient_kernel(boundary_type,self.ps.edge_number[None],raw_data,k,result_data)

    def Voronoi2_calculate_scalar_laplace(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=2):
        self.Voronoi2_calculate_scalar_gradient(raw_data,self.ps.Voronoi_tem1,verbose,boundary_type)
        self.Voronoi2_calculate_vector_divergence(self.ps.Voronoi_tem1,result_data,verbose,boundary_type)

    def Voronoi2_calculate_vector_laplace(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=5):
        self.Voronoi2_calculate_vector_gradient(raw_data,self.ps.Voronoi_tem3,verbose,boundary_type=boundary_type)
        self.Voronoi2_calculate_matrix_divergence(self.ps.Voronoi_tem3,result_data,verbose,boundary_type=boundary_type)

#######################################################
### uncallable divergence
######################################################
    @ti.kernel
    def _Voronoi2_calculate_matrix_divergence_kernel(
        self,
        boundary_type:int,
        edge_number:int,
        raw_data:ti.template(),
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            for k in range(self.ps.dim):
                self._Voronoi2_calculate_matrix_divergence_func(
                    boundary_type,
                    I,
                    edge_number,
                    k,
                    self.ps.vor_edge_position,
                    self.ps.vor_points,
                    self.ps.vor_edge_area,
                    raw_data,
                    result_data
                )

    @ti.func
    def _Voronoi2_calculate_matrix_divergence_func(
        self,
        boundary_type:int,
        edge_index:int,
        edge_number:int,
        dim_ind:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_area:ti.template(),
        value_src:ti.template(),
        div_dist:ti.template()
    ):

        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if((p1!=0 or p2!=0)):
                p_fluid_fluid,q_fluid_fluid=self.ps.fluid_fluid_interface(p1,p2)
                p_solid_fluid,q_solid_fluid=self.ps.solid_fluid_interface(p1,p2)
                p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                    Aij=edge_area[edge_index]
                    V1=self.ps.vor_regions_volume[p_fluid_fluid]
                    V2=self.ps.vor_regions_volume[q_fluid_fluid]
                    value_src_vec1=ti.Vector([ value_src[p_fluid_fluid][dim_ind,ii] for ii in range(self.ps.dim)])
                    value_src_vec2=ti.Vector([ value_src[q_fluid_fluid][dim_ind,ii] for ii in range(self.ps.dim)])
                    dist=points[q_fluid_fluid]-points[p_fluid_fluid]
                    if(dist.norm()>1e-10):
                        dist=dist/dist.norm()
                    else:
                        dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                    div_dist[p_fluid_fluid][dim_ind]+=1/V1*Aij*0.5*dist.dot(value_src_vec2-value_src_vec1)
                    div_dist[q_fluid_fluid][dim_ind]+=1/V2*Aij*0.5*(-dist).dot(value_src_vec1-value_src_vec2)

                elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                    Aij=edge_area[edge_index]
                    V2=self.ps.vor_regions_volume[q_solid_fluid]
                    value_src_vec1=ti.Vector([ value_src[p_solid_fluid][dim_ind,ii] for ii in range(self.ps.dim)])
                    value_src_vec2=ti.Vector([ value_src[q_solid_fluid][dim_ind,ii] for ii in range(self.ps.dim)])
                    dist=points[q_solid_fluid]-points[p_solid_fluid]
                    if(dist.norm()>1e-10):
                        dist=dist/dist.norm()
                    else:
                        dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                    div_dist[q_solid_fluid][dim_ind]+=1/V2*Aij*0.5*(-dist).dot(value_src_vec1-value_src_vec2)
                elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                    # because the value of air is set to fluid
                    pass
    @ti.kernel
    def _Voronoi2_calculate_vector_divergence_kernel(
        self,
        boundary_type:int,
        edge_number:int,
        raw_data:ti.template(),
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi2_calculate_vector_divergence_func(
                boundary_type,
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
    def _Voronoi2_calculate_vector_divergence_func(
        self,
        boundary_type:int,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_center:ti.template(),
        edge_area:ti.template(),
        value_src:ti.template(),
        div_dist:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if((p1!=0 or p2!=0)):
                p_fluid_fluid,q_fluid_fluid=self.ps.fluid_fluid_interface(p1,p2)
                p_solid_fluid,q_solid_fluid=self.ps.solid_fluid_interface(p1,p2)
                p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                if(boundary_type==1):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_fluid_fluid]
                        V2=self.ps.vor_regions_volume[q_fluid_fluid]
                        dist=points[q_fluid_fluid]-points[p_fluid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        div_dist[p_fluid_fluid]+=Aij*0.5*dist.dot(value_src[q_fluid_fluid]-value_src[p_fluid_fluid])
                        div_dist[q_fluid_fluid]+=Aij*0.5*(-dist).dot(value_src[p_fluid_fluid]-value_src[q_fluid_fluid])
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V2=self.ps.vor_regions_volume[q_solid_fluid]
                        dist=points[q_solid_fluid]-points[p_solid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])

                        div_dist[q_solid_fluid]+=Aij*0.5*(-dist).dot(value_src[p_solid_fluid]-value_src[q_solid_fluid])
                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        # because the value of air is set to fluid
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_air_fluid]
                        V2=self.ps.vor_regions_volume[q_air_fluid]
                        dist=points[q_air_fluid]-points[p_air_fluid]
                        lij=dist.norm()
                        dij_lij,dji_lij=0.0,0.0
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                            dij_lij=abs((points[p_air_fluid]-edge_center[edge_index]).dot(dist))
                            dji_lij=abs((points[q_air_fluid]-edge_center[edge_index]).dot(dist))
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                elif(boundary_type==2 or boundary_type==6):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_fluid_fluid]
                        V2=self.ps.vor_regions_volume[q_fluid_fluid]
                        dist=points[q_fluid_fluid]-points[p_fluid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])

                        div_dist[p_fluid_fluid]+=Aij*0.5*dist.dot(value_src[q_fluid_fluid]-value_src[p_fluid_fluid])
                        div_dist[q_fluid_fluid]+=Aij*0.5*(-dist).dot(value_src[p_fluid_fluid]-value_src[q_fluid_fluid])
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V2=self.ps.vor_regions_volume[q_solid_fluid]
                        dist=points[q_solid_fluid]-points[p_solid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        new_air_value_src=(self.ps.v[q_solid_fluid]-self.ps.v[p_solid_fluid])


                        div_dist[q_solid_fluid]+=Aij*0.5*(-dist).dot(-value_src[q_solid_fluid])
                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V2=self.ps.vor_regions_volume[q_air_fluid]
                        dist=points[q_air_fluid]-points[p_air_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        div_dist[q_air_fluid]+=Aij*0.5*(-dist).dot(value_src[p_air_fluid]-value_src[q_air_fluid])
#######################################################
### uncallable gradient
######################################################

    @ti.kernel
    def _Voronoi2_calculate_scalar_gradient_kernel(
        self,
        boundary_type:int,
        edge_number:int,
        raw_data:ti.template(),
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi2_calculate_scalar_gradient_func(
                boundary_type,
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
    def _Voronoi2_calculate_scalar_gradient_func(
        self,
        boundary_type:int,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_center:ti.template(),
        edge_area:ti.template(),
        value_src:ti.template(),
        div_dist:ti.template()
    ):

        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if(p1!=0 or p2!=0):
                p_fluid_fluid,q_fluid_fluid=self.ps.fluid_fluid_interface(p1,p2)
                p_solid_fluid,q_solid_fluid=self.ps.solid_fluid_interface(p1,p2)
                p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                if(boundary_type==4):
                    pass
                elif(boundary_type==6):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_fluid_fluid]
                        V2=self.ps.vor_regions_volume[q_fluid_fluid]
                        dist=points[q_fluid_fluid]-points[p_fluid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        div_dist[p_fluid_fluid]+=1/V1*Aij*0.5*(-dist)*(value_src[p_fluid_fluid]-value_src[q_fluid_fluid])
                        div_dist[q_fluid_fluid]+=1/V2*Aij*0.5*dist*(value_src[q_fluid_fluid]-value_src[p_fluid_fluid])
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_solid_fluid]
                        V2=self.ps.vor_regions_volume[q_solid_fluid]
                        dist=points[q_solid_fluid]-points[p_solid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        new_air_value_src=value_src[q_solid_fluid]+(points[p_solid_fluid]-points[q_solid_fluid]).dot(self.ps.v[q_solid_fluid])

                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_air_fluid]
                        V2=self.ps.vor_regions_volume[q_air_fluid]
                        dist=points[q_air_fluid]-points[p_air_fluid]
                        ratio=0.0
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                            ratio=abs(dist.dot(points[p_air_fluid]-edge_center[edge_index])/dist.dot(points[q_air_fluid]-edge_center[edge_index]))
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        new_air_value_src=0.0
                        div_dist[p_air_fluid]+=1/V1*Aij*0.5*(-dist)*(new_air_value_src-value_src[q_air_fluid])
                        div_dist[q_air_fluid]+=1/V2*Aij*0.5*dist*(value_src[q_air_fluid]-new_air_value_src)

                elif(boundary_type==2):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_fluid_fluid]
                        V2=self.ps.vor_regions_volume[q_fluid_fluid]
                        dist=points[q_fluid_fluid]-points[p_fluid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        div_dist[p_fluid_fluid]+=1/V1*Aij*0.5*(-dist)*(value_src[p_fluid_fluid]-value_src[q_fluid_fluid])
                        div_dist[q_fluid_fluid]+=1/V2*Aij*0.5*dist*(value_src[q_fluid_fluid]-value_src[p_fluid_fluid])
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_solid_fluid]
                        V2=self.ps.vor_regions_volume[q_solid_fluid]
                        dist=points[q_solid_fluid]-points[p_solid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        new_air_value_src=value_src[q_solid_fluid]+(points[p_solid_fluid]-points[q_solid_fluid]).dot(self.ps.v[q_solid_fluid])

                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        V1=self.ps.vor_regions_volume[p_air_fluid]
                        V2=self.ps.vor_regions_volume[q_air_fluid]
                        dist=points[q_air_fluid]-points[p_air_fluid]
                        ratio=0.0
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                            ratio=abs(dist.dot(points[p_air_fluid]-edge_center[edge_index])/dist.dot(points[q_air_fluid]-edge_center[edge_index]))
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])

                        surface_value=0
                        new_air_value_src=0.0
                        div_dist[p_air_fluid]+=1/V1*Aij*0.5*(-dist)*(new_air_value_src-value_src[q_air_fluid])
                        div_dist[q_air_fluid]+=1/V2*Aij*0.5*dist*(value_src[q_air_fluid]-new_air_value_src)


    @ti.kernel
    def _Voronoi2_calculate_vector_gradient_kernel(
        self,
        boundary_type:int,
        edge_number:int,
        raw_data:ti.template(),
        raw_data_dim_ind:int,
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi2_calculate_vector_gradient_func(
                boundary_type,
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_area,
                raw_data,
                raw_data_dim_ind,
                result_data
            )

    @ti.func
    def _Voronoi2_calculate_vector_gradient_func(
        self,
        boundary_type:int,
        edge_index:ti.template(),
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_area:ti.template(),
        value_src:ti.template(),
        raw_data_dim_ind:int,
        div_dist:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if(p1!=0 or p2!=0):
                p_fluid_fluid,q_fluid_fluid=self.ps.fluid_fluid_interface(p1,p2)
                p_solid_fluid,q_solid_fluid=self.ps.solid_fluid_interface(p1,p2)
                p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                if(boundary_type==3):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        dist=points[q_fluid_fluid]-points[p_fluid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        vec1=Aij*0.5*(-dist)*(value_src[p_fluid_fluid][raw_data_dim_ind]-value_src[q_fluid_fluid][raw_data_dim_ind])
                        vec2=Aij*0.5*dist*(value_src[q_fluid_fluid][raw_data_dim_ind]-value_src[p_fluid_fluid][raw_data_dim_ind])
                        for k in range(self.ps.dim):
                            div_dist[p_fluid_fluid][raw_data_dim_ind,k]+=vec1[k]/self.ps.vor_regions_volume[p_fluid_fluid]
                            div_dist[q_fluid_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_fluid_fluid]
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        dist=points[q_solid_fluid]-points[p_solid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        new_value_src_p=points[p_solid_fluid]
                        vec2=Aij*0.5*dist*(value_src[q_solid_fluid][raw_data_dim_ind]-new_value_src_p[raw_data_dim_ind])
                        for k in range(self.ps.dim):
                            div_dist[q_solid_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_solid_fluid]
                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        dist=points[q_air_fluid]-points[p_air_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        new_value_src=points[q_air_fluid]-points[p_air_fluid]
                        vec2=Aij*0.5*dist*(new_value_src[raw_data_dim_ind])
                        for k in range(self.ps.dim):
                            div_dist[q_air_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_air_fluid]
                elif(boundary_type==5):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        dist=points[q_fluid_fluid]-points[p_fluid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        vec1=Aij*0.5*(-dist)*(value_src[p_fluid_fluid][raw_data_dim_ind]-value_src[q_fluid_fluid][raw_data_dim_ind])
                        vec2=Aij*0.5*dist*(value_src[q_fluid_fluid][raw_data_dim_ind]-value_src[p_fluid_fluid][raw_data_dim_ind])
                        for k in range(self.ps.dim):
                            div_dist[p_fluid_fluid][raw_data_dim_ind,k]+=vec1[k]/self.ps.vor_regions_volume[p_fluid_fluid]
                            div_dist[q_fluid_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_fluid_fluid]
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        dist=points[q_solid_fluid]-points[p_solid_fluid]
                        if(dist.norm()>1e-10):
                            dist=dist/dist.norm()
                        else:
                            dist=ti.Vector([0.0 for ii in range(self.ps.dim)])
                        vec2=Aij*0.5*dist*(value_src[q_solid_fluid][raw_data_dim_ind]-value_src[p_solid_fluid][raw_data_dim_ind])
                        for k in range(self.ps.dim):
                            div_dist[q_solid_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_solid_fluid]
                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        pass
#######################################################
### uncallable laplace
######################################################
