import taichi as ti
import numpy as np
from solver.basic.basic import Basic
@ti.data_oriented
class Math(Basic):
    def __init__(self, particle_system):
        Basic.__init__(self,particle_system)
        self.ps = particle_system


    @ti.kernel
    def multiply_matrix(self, src1:ti.template(),src2:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(self.ps.x):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=src1[I]@src2[I]

    @ti.kernel
    def multiply_matrix_transpose(self, src1:ti.template(),src2:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(self.ps.x):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=src1[I].transpose()@src2[I]

    @ti.kernel
    def multiply_field_sclar(self, field: ti.template(), time_step: float,only_element:int):
        for I in ti.grouped(self.ps.x):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                    field[I] *= time_step

    @ti.kernel
    def max_vector(self,vec:ti.template(),only_element:int,max_norm:ti.template()):
        max_norm[None]=0.0
        for p_i in ti.grouped(vec):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[p_i]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[p_i]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[p_i]==self.ps.material_fluid and self.ps.boundary_point_detect[p_i]==0)
               ):
                ti.atomic_max(max_norm[None], vec[p_i].norm())

    @ti.func
    def trace(self,mat):
        val=0.0
        for i in range(mat.n):
            val+=mat[i,i]
        return val


    @ti.kernel
    def add(self, src1:ti.template(),src2:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0) or\
               (only_element==4 and (self.ps.is_dynamic[I]==self.ps.material_fluid or self.ps.is_dynamic[I]==self.ps.material_air))
               ):
                dist[I]=src1[I]+src2[I]

    @ti.kernel
    def normalize(self, src:ti.template(),only_element:int):
        for I in ti.grouped(src):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                if(src[I].norm()>1e-10):
                    src[I]=src[I]/src[I].norm()

    @ti.kernel
    def add_constant(self, src1:ti.template(),src2:float,dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=src1[I]+src2

    @ti.kernel
    def mod(self, src1:ti.template(),src2:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=src1[I]%src2[I]

    @ti.kernel
    def mod_constant(self, src1:ti.template(),src2:float,dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=src1[I]%src2

    @ti.kernel
    def divide(self, src1:ti.template(),src2:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                if(abs(src2[I])>1e-14):
                    dist[I]=src1[I]/src2[I]

    @ti.kernel
    def minus(self, src1:ti.template(),src2:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=src1[I]-src2[I]

    @ti.kernel
    def vector_dot(self, src1:ti.template(),src2:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=src1[I].dot(src2[I])

    @ti.kernel
    def scalar_multiply(self, a:float,src:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0) or\
               (only_element==4 and (self.ps.is_dynamic[I]==self.ps.material_fluid or self.ps.is_dynamic[I]==self.ps.material_air))
               ):
                dist[I]=a*src[I]

    @ti.kernel
    def element_wise_multiply(self, src1:ti.template(),src2:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(dist):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=src1[I]*src2[I]

    @ti.kernel
    def near_zero_maximum(self,src:ti.template(),epsilon:float,only_element:int) -> bool:
        self.check[0]=1
        self.check_assign[0]=0
        for I in ti.grouped(src):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                if(abs(src[I])>epsilon and self.check_assign[0]==0):
                    self.check_assign[0]=1
                    self.check[0]=0
        res=True
        if(self.check[0]==0):
            res=False
        return res

    @ti.kernel
    def abs(self,src:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(src):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=abs(src[I])

    def avg(self,src:ti.template(),only_element:int):
        result=0.0
        result=self.sum(src,only_element)
        result=result/self.ps.particle_max_num
        return result

    def abs_avg(self,src:ti.template(),tem:ti.template(),only_element:int):
        self.abs(src,tem,only_element)
        avg=self.avg(tem,only_element)
        return avg

    def near_zero_avg(self,src:ti.template(),epsilon:float,only_element:int) -> bool:
        avg=self.avg(src,only_element)
        return abs(avg)<epsilon

    def near_zero_abs_avg(self,src:ti.template(),tem:ti.template(),epsilon:float,only_element:int) -> bool:
        avg=self.abs_avg(src,only_element)
        return abs(avg)<epsilon

    @ti.kernel
    def sum(self,src:ti.template(),only_element:int)->float:
        res=0.0
        for I in ti.grouped(src):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
            ):
                res+=src[I]
        return res

    def dot_multiply(self, src1:ti.template(),src2:ti.template(),tem:ti.template(),only_element=0):
        self.element_wise_multiply(src1,src2,tem,only_element)
        result=0.0
        result=self.sum(tem,only_element)
        return result
