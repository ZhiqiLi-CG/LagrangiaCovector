import taichi as ti
import numpy as np
from solver.basic.kernel import Kernel
from scipy.spatial import Voronoi
from scipy.spatial import KDTree
from solver.math_solver.different_diff_scheme.voronoi_diff_base import Voronoi_Diff_Base
@ti.data_oriented
class Voronoi3_Diff_Operator(Voronoi_Diff_Base):
    def __init__(self, particle_system,density_0):
        Voronoi_Diff_Base.__init__(self,particle_system,density_0)
########################################################
### info
#########################################################
    def Voronoi3_pre_calculation(self):
        self._Voronoi_calculate_info()

#######################################################
### diff operator
######################################################
    def Voronoi3_calculate_vector_divergence(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=1):
        result_data.fill(0)
        self._Voronoi3_calculate_vector_divergence_kernel(boundary_type,self.ps.edge_number[None],raw_data,result_data)

    def Voronoi3_calculate_scalar_gradient(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=2):
        result_data.fill(0)
        self._Voronoi3_calculate_scalar_gradient_kernel(boundary_type,self.ps.edge_number[None],raw_data,result_data)

    def Voronoi3_calculate_matrix_divergence(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=5):
        result_data.fill(0)
        self._Voronoi3_calculate_matrix_divergence_kernel(boundary_type,self.ps.edge_number[None],raw_data,result_data)


    def Voronoi3_calculate_vector_gradient(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=3):
        result_data.fill(0)
        for k in range(self.ps.dim):
            self._Voronoi3_calculate_vector_gradient_kernel(boundary_type,self.ps.edge_number[None],raw_data,k,result_data)

    def Voronoi3_calculate_scalar_laplace(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=2):
        self.Voronoi3_calculate_scalar_gradient(raw_data,self.ps.Voronoi_tem1,verbose,boundary_type)
        self.Voronoi3_calculate_vector_divergence(self.ps.Voronoi_tem1,result_data,verbose,boundary_type)

    def Voronoi3_calculate_vector_laplace(self,raw_data:ti.template(),result_data:ti.template(),verbose:bool,boundary_type=5):
        self.Voronoi3_calculate_vector_gradient(raw_data,self.ps.Voronoi_tem3,verbose,boundary_type=boundary_type)
        self.Voronoi3_calculate_matrix_divergence(self.ps.Voronoi_tem3,result_data,verbose,boundary_type=boundary_type)

#######################################################
### uncallable divergence
######################################################
    @ti.kernel
    def _Voronoi3_calculate_matrix_divergence_kernel(
        self,
        boundary_type:int,
        edge_number:int,
        raw_data:ti.template(),
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            for k in range(self.ps.dim):
                self._Voronoi3_calculate_matrix_divergence_func(
                    boundary_type,
                    I,
                    edge_number,
                    k,
                    self.ps.vor_edge_position,
                    self.ps.vor_points,
                    self.ps.vor_edge_center,
                    self.ps.vor_edge_area,
                    raw_data,
                    result_data
                )

    @ti.func
    def _Voronoi3_calculate_matrix_divergence_func(
        self,
        boundary_type:int,
        edge_index:int,
        edge_number:int,
        dim_ind:int,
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
                if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                    Aij=edge_area[edge_index]
                    lij=(points[p_fluid_fluid]-points[q_fluid_fluid]).norm()
                    V1=self.ps.vor_regions_volume[p_fluid_fluid]
                    V2=self.ps.vor_regions_volume[q_fluid_fluid]
                    if(lij>1e-10):
                        centroid=edge_center[edge_index]
                        value_src_vec1=ti.Vector([ value_src[p_fluid_fluid][dim_ind,ii] for ii in range(self.ps.dim)])
                        value_src_vec2=ti.Vector([ value_src[q_fluid_fluid][dim_ind,ii] for ii in range(self.ps.dim)])
                        div_dist[p_fluid_fluid][dim_ind]+=1/V1*Aij/lij*(points[q_fluid_fluid]-centroid).dot(value_src_vec2-value_src_vec1)
                        div_dist[q_fluid_fluid][dim_ind]+=1/V2*Aij/lij*(points[p_fluid_fluid]-centroid).dot(value_src_vec1-value_src_vec2)
                elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                    Aij=edge_area[edge_index]
                    lij=(points[p_solid_fluid]-points[q_solid_fluid]).norm()
                    V2=self.ps.vor_regions_volume[q_solid_fluid]
                    if(lij>1e-10):
                        centroid=edge_center[edge_index]
                        value_src_vec1=ti.Vector([ value_src[p_solid_fluid][dim_ind,ii] for ii in range(self.ps.dim)])
                        value_src_vec2=ti.Vector([ value_src[q_solid_fluid][dim_ind,ii] for ii in range(self.ps.dim)])
                        div_dist[q_solid_fluid][dim_ind]+=1/V2*Aij/lij*(points[p_solid_fluid]-centroid).dot(value_src_vec1-value_src_vec2)

                elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                    # because the value of air is set to fluid
                    pass

    @ti.kernel
    def _Voronoi3_calculate_vector_divergence_kernel(
        self,
        boundary_type:int,
        edge_number:int,
        raw_data:ti.template(),
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi3_calculate_vector_divergence_func(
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
    def _Voronoi3_calculate_vector_divergence_func(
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
                        lij=(points[p_fluid_fluid]-points[q_fluid_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_fluid_fluid]
                        V2=self.ps.vor_regions_volume[q_fluid_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[p_fluid_fluid]+=-Aij/lij*((points[q_fluid_fluid]-centroid).dot(value_src[q_fluid_fluid])-(points[p_fluid_fluid]-centroid).dot(value_src[p_fluid_fluid]))
                            div_dist[q_fluid_fluid]+=-Aij/lij*((points[p_fluid_fluid]-centroid).dot(value_src[p_fluid_fluid])-(points[q_fluid_fluid]-centroid).dot(value_src[q_fluid_fluid]))
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_solid_fluid]-points[q_solid_fluid]).norm()
                        V2=self.ps.vor_regions_volume[q_solid_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[q_solid_fluid]+=-Aij/lij*((points[p_solid_fluid]-points[q_solid_fluid]).dot(value_src[p_solid_fluid]))
                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_air_fluid]-points[q_air_fluid]).norm()
                        dist=(points[p_air_fluid]-points[q_air_fluid])
                        V2=self.ps.vor_regions_volume[q_air_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[q_air_fluid]+=-Aij/lij*((points[p_air_fluid]-centroid).dot(value_src[q_air_fluid])-(points[q_air_fluid]-centroid).dot(value_src[q_air_fluid]))

                elif(boundary_type==2 or boundary_type==6):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_fluid_fluid]-points[q_fluid_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_fluid_fluid]
                        V2=self.ps.vor_regions_volume[q_fluid_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[p_fluid_fluid]+=-Aij/lij*((points[q_fluid_fluid]-centroid).dot(value_src[q_fluid_fluid])-(points[p_fluid_fluid]-centroid).dot(value_src[p_fluid_fluid]))
                            div_dist[q_fluid_fluid]+=-Aij/lij*((points[p_fluid_fluid]-centroid).dot(value_src[p_fluid_fluid])-(points[q_fluid_fluid]-centroid).dot(value_src[q_fluid_fluid]))
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_solid_fluid]-points[q_solid_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_solid_fluid]
                        V2=self.ps.vor_regions_volume[q_solid_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_air_fluid]-points[q_air_fluid]).norm()
                        V2=self.ps.vor_regions_volume[q_air_fluid]
                        dist=(points[p_air_fluid]-points[q_air_fluid])
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[q_air_fluid]+=-Aij/lij*((points[p_air_fluid]-centroid).dot(value_src[q_air_fluid])-(points[q_air_fluid]-centroid).dot(value_src[q_air_fluid]))

######################################################
### Preconditioner calculation
#####################################################
    def Voronoi3_calculate_pre_conditioner(
        self
    ):
        self._Voronoi3_calculate_pre_conditioner_kernel(self.ps.edge_number[None])
        self.set_jaccobi_preconditioener()

    @ti.kernel
    def _Voronoi3_calculate_pre_conditioner_kernel(
        self,
        edge_number:int,
    ):
        self.ps.CG_Jaccobi_pre1.fill(0.0)
        self.ps.CG_Jaccobi_pre2.fill(0.0)
        self.ps.CG_Jaccobi_pre3.fill(0.0)
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi3_calculate_pre_conditioner_func(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_center,
                self.ps.vor_edge_area
            )

    @ti.func
    def _Voronoi3_calculate_pre_conditioner_func(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_center:ti.template(),
        edge_area:ti.template(),
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if(p1!=0 or p2!=0):
                p_fluid_fluid,q_fluid_fluid=self.ps.fluid_fluid_interface(p1,p2)
                p_solid_fluid,q_solid_fluid=self.ps.solid_fluid_interface(p1,p2)
                p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                    Aij=edge_area[edge_index]
                    lij=(points[p_fluid_fluid]-points[q_fluid_fluid]).norm()
                    V1=self.ps.vor_regions_volume[p_fluid_fluid]
                    V2=self.ps.vor_regions_volume[q_fluid_fluid]
                    if(lij>1e-10):
                        centroid=edge_center[edge_index]
                        self.ps.CG_Jaccobi_pre1[p_fluid_fluid]+=-Aij/lij*(points[p_fluid_fluid]-centroid)
                        self.ps.CG_Jaccobi_pre3[p_fluid_fluid]+=-Aij/lij*(points[p_fluid_fluid]-centroid)
                        self.ps.CG_Jaccobi_pre2[p_fluid_fluid]+=1/V2*(Aij/lij*(points[p_fluid_fluid]-centroid).norm())**2
                        self.ps.CG_Jaccobi_pre1[q_fluid_fluid]+=-Aij/lij*(points[q_fluid_fluid]-centroid)
                        self.ps.CG_Jaccobi_pre3[q_fluid_fluid]+=-Aij/lij*(points[q_fluid_fluid]-centroid)
                        self.ps.CG_Jaccobi_pre2[q_fluid_fluid]+=1/V1*(Aij/lij*(points[q_fluid_fluid]-centroid).norm())**2

                elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                    Aij=edge_area[edge_index]
                    lij=(points[p_solid_fluid]-points[q_solid_fluid]).norm()
                    V1=self.ps.vor_regions_volume[p_solid_fluid]
                    V2=self.ps.vor_regions_volume[q_solid_fluid]
                    if(lij>1e-10):
                        centroid=edge_center[edge_index]

                elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                    Aij=edge_area[edge_index]
                    dist=(points[p_air_fluid]-points[q_air_fluid])
                    lij=(points[p_air_fluid]-points[q_air_fluid]).norm()
                    V1=self.ps.vor_regions_volume[p_air_fluid]
                    V2=self.ps.vor_regions_volume[q_air_fluid]
                    if(lij>1e-10):
                        centroid=edge_center[edge_index]
                        ratio=abs(dist.dot(points[p_air_fluid]-centroid)/dist.dot(points[q_air_fluid]-centroid))
                        self.ps.CG_Jaccobi_pre1[q_air_fluid]+=-Aij/lij*(points[q_air_fluid]-centroid)*(ratio+1)
                        self.ps.CG_Jaccobi_pre3[q_air_fluid]+=-Aij/lij*(points[q_air_fluid]-centroid)*(ratio+1)

#######################################################
### uncallable gradient
######################################################

    @ti.kernel
    def _Voronoi3_calculate_scalar_gradient_kernel(
        self,
        boundary_type:int,
        edge_number:int,
        raw_data:ti.template(),
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi3_calculate_scalar_gradient_func(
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
    def _Voronoi3_calculate_scalar_gradient_func(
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
                        lij=(points[p_fluid_fluid]-points[q_fluid_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_fluid_fluid]
                        V2=self.ps.vor_regions_volume[q_fluid_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[p_fluid_fluid]+=1/V1*Aij/lij*(points[p_fluid_fluid]-centroid)*(value_src[p_fluid_fluid]-value_src[q_fluid_fluid])
                            div_dist[q_fluid_fluid]+=1/V2*Aij/lij*(points[q_fluid_fluid]-centroid)*(value_src[q_fluid_fluid]-value_src[p_fluid_fluid])

                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_solid_fluid]-points[q_solid_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_solid_fluid]
                        V2=self.ps.vor_regions_volume[q_solid_fluid]
                        if(lij>1e-10):
                            pass

                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        dist=(points[p_air_fluid]-points[q_air_fluid])
                        lij=(points[p_air_fluid]-points[q_air_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_air_fluid]
                        V2=self.ps.vor_regions_volume[q_air_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[q_air_fluid]+=1/V2*Aij/lij*((points[q_air_fluid]-points[p_air_fluid])*(value_src[q_air_fluid]))
                elif(boundary_type==2):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_fluid_fluid]-points[q_fluid_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_fluid_fluid]
                        V2=self.ps.vor_regions_volume[q_fluid_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[p_fluid_fluid]+=1/V1*Aij/lij*(points[p_fluid_fluid]-centroid)*(value_src[p_fluid_fluid]-value_src[q_fluid_fluid])
                            div_dist[q_fluid_fluid]+=1/V2*Aij/lij*(points[q_fluid_fluid]-centroid)*(value_src[q_fluid_fluid]-value_src[p_fluid_fluid])

                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_solid_fluid]-points[q_solid_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_solid_fluid]
                        V2=self.ps.vor_regions_volume[q_solid_fluid]
                        if(lij>1e-10):
                            pass

                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        dist=(points[p_air_fluid]-points[q_air_fluid])
                        lij=(points[p_air_fluid]-points[q_air_fluid]).norm()
                        V1=self.ps.vor_regions_volume[p_air_fluid]
                        V2=self.ps.vor_regions_volume[q_air_fluid]
                        if(lij>1e-10):
                            centroid=edge_center[edge_index]
                            div_dist[q_air_fluid]+=1/V2*Aij/lij*((points[q_air_fluid]-points[p_air_fluid])*(value_src[q_air_fluid]))
    @ti.kernel
    def _Voronoi3_calculate_vector_gradient_kernel(
        self,
        boundary_type:int,
        edge_number:int,
        raw_data:ti.template(),
        raw_data_dim_ind:int,
        result_data:ti.template()
    ):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi3_calculate_vector_gradient_func(
                boundary_type,
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_center,
                self.ps.vor_edge_area,
                raw_data,
                raw_data_dim_ind,
                result_data
            )

    @ti.func
    def _Voronoi3_calculate_vector_gradient_func(
        self,
        boundary_type:int,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_center:ti.template(),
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
                        lij=(points[p_fluid_fluid]-points[q_fluid_fluid]).norm()
                        if(lij>1e-15):
                            centroid=edge_center[edge_index]
                            vec1=Aij/lij*(points[p_fluid_fluid]-centroid)*(value_src[p_fluid_fluid][raw_data_dim_ind]-value_src[q_fluid_fluid][raw_data_dim_ind])
                            vec2=Aij/lij*(points[q_fluid_fluid]-centroid)*(value_src[q_fluid_fluid][raw_data_dim_ind]-value_src[p_fluid_fluid][raw_data_dim_ind])
                            for k in range(self.ps.dim):
                                div_dist[p_fluid_fluid][raw_data_dim_ind,k]+=vec1[k]/self.ps.vor_regions_volume[p_fluid_fluid]
                                div_dist[q_fluid_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_fluid_fluid]
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_solid_fluid]-points[q_solid_fluid]).norm()
                        if(lij>1e-15):
                            centroid=edge_center[edge_index]
                            new_value_src=points[q_solid_fluid]-points[p_solid_fluid]
                            vec2=Aij/lij*(points[q_solid_fluid]-centroid)*(new_value_src[raw_data_dim_ind])

                            for k in range(self.ps.dim):
                                div_dist[q_solid_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_solid_fluid]
                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_air_fluid]-points[q_air_fluid]).norm()
                        if(lij>1e-15):
                            centroid=edge_center[edge_index]
                            new_value_src=points[q_air_fluid]-points[p_air_fluid]
                            vec2=Aij/lij*(points[q_air_fluid]-centroid)*(new_value_src[raw_data_dim_ind])
                            for k in range(self.ps.dim):
                                div_dist[q_air_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_air_fluid]

                elif(boundary_type==5):
                    if(p_fluid_fluid!=-1 and q_fluid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_fluid_fluid]-points[q_fluid_fluid]).norm()
                        if(lij>1e-15):
                            centroid=edge_center[edge_index]
                            vec1=Aij/lij*(points[p_fluid_fluid]-centroid)*(value_src[p_fluid_fluid][raw_data_dim_ind]-value_src[q_fluid_fluid][raw_data_dim_ind])
                            vec2=Aij/lij*(points[q_fluid_fluid]-centroid)*(value_src[q_fluid_fluid][raw_data_dim_ind]-value_src[p_fluid_fluid][raw_data_dim_ind])
                            for k in range(self.ps.dim):
                                div_dist[p_fluid_fluid][raw_data_dim_ind,k]+=vec1[k]/self.ps.vor_regions_volume[p_fluid_fluid]
                                div_dist[q_fluid_fluid][raw_data_dim_ind,k]+=vec2[k]/self.ps.vor_regions_volume[q_fluid_fluid]
                    elif(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        Aij=edge_area[edge_index]
                        lij=(points[p_solid_fluid]-points[q_solid_fluid]).norm()
                        dist=(points[p_solid_fluid]-points[q_solid_fluid])
                        if(lij>1e-15):
                            dist=dist/lij
                            centroid=edge_center[edge_index]
                            new_diff=(value_src[q_solid_fluid]-value_src[p_solid_fluid]).dot(dist)*dist
                            vec2=Aij/lij*(points[q_solid_fluid]-centroid)*(new_diff[raw_data_dim_ind])
                    elif(p_air_fluid!=-1 and q_air_fluid!=-1):
                        pass
#######################################################
### uncallable laplace
######################################################
