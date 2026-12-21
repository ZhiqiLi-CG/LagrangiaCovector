import taichi as ti
import numpy as np
import math
from scipy import sparse
from scipy.sparse import linalg

from solver.basic.math import Math

@ti.data_oriented
class CG_Solver(Math):
    def __init__(self, particle_system):
        Math.__init__(self,particle_system)
        self.ps = particle_system

    @ti.kernel
    def Jacobi_Preconditioner(self,field:ti.template(),calculate_diagnal:ti.template()):
        for I in ti.grouped(field):
            field[I]=calculate_diagnal(I)

    def CG_iter(
            self,
            jacobi_pre,
            calculate_Ax,
            x:ti.template(),
            b:ti.template(),
            residual:ti.template(),
            z:ti.template(),
            p:ti.template(),
            tem1:ti.template(),
            tem2:ti.template(),
            N_iter:int,
            epsilon:float,
            verbose:bool,
            this_time:int
        ):
        only_element=1 # only fluid will be calculated
        if(this_time==0):
            calculate_Ax(x,tem1,verbose,2)
        else:
            calculate_Ax(x,tem1,verbose,6)
        self.minus(b,tem1,residual,only_element)
        self.element_wise_multiply(residual,jacobi_pre,z,only_element)
        self.assign(z,p,only_element)
        rz,r1z1=0.0,0.0
        r1z1=self.dot_multiply(residual,z,tem2,only_element)
        a,b=0.0,0.0
        for i in range(N_iter):
            res=self.dot_multiply(residual,residual,tem2,only_element)
            res=math.sqrt(res/self.ps.fluid_particle_num[None])
            if(verbose and self.ps.debug==1):
                print(f"CG avg iter{i}:{res}")
            if(res<epsilon):
                break
            else:
                rz=r1z1
                calculate_Ax(p,tem1,verbose,6)
                if(abs(self.dot_multiply(p,tem1,tem2,only_element))<1e-34):
                    break
                a=rz/(self.dot_multiply(p,tem1,tem2,only_element))
                self.scalar_multiply(a,p,tem2,only_element)
                self.add(x,tem2,x,only_element)
                self.scalar_multiply(a,tem1,tem2,only_element)
                self.minus(residual,tem2,residual,only_element)
                self.element_wise_multiply(residual,jacobi_pre,z,only_element)
                r1z1=self.dot_multiply(residual,z,tem2,only_element)
                b=r1z1/rz
                self.scalar_multiply(b,p,tem2,only_element)
                self.add(z,tem2,p,only_element)
