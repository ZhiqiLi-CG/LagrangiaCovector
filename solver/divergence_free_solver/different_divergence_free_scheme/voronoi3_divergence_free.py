import taichi as ti
import numpy as np
from scipy.spatial import Voronoi
from scipy.spatial import KDTree
from solver.divergence_free_solver.different_divergence_free_scheme.divergence_free_base import Divergece_Free_Base

@ti.data_oriented
class Voronoi3_Divergece_Free(Divergece_Free_Base):
    def __init__(self, particle_system,density_0,dt,lax,epsilon):
        Divergece_Free_Base.__init__(self,particle_system,density_0,dt,lax)
        self.epsilon=epsilon

    @ti.func
    def Voronoi3_calculate_diagnal(self,I):
        res=1000
        return res


    @ti.kernel
    def set_init_pressure(self):
        for I in ti.grouped(self.ps.x):
            if(self.ps.is_dynamic[I]==self.ps.material_fluid):
                self.ps.pressure[I]=-0.5*self.ps.dt[None]*self.ps.tem_v[I].dot(self.ps.tem_v[I])
    @ti.kernel
    def minus_previous_pressure(self,grad:ti.template(),v2_grad:ti.template()):
        for I in ti.grouped(self.ps.x):
            if(self.ps.is_dynamic[I]== self.ps.material_fluid and self.ps.has_been_surface[I]==0):
                for i in range(self.ps.dim):
                    self.ps.v[I][i]=self.ps.long_v[I][i]-grad[I][i]+v2_grad[I][i]*self.ps.dt[None]

    def calculate_grad_dv_and_minus(self,tem_v:ti.template(),prev_grad:ti.template()):
        self.vector_dot(tem_v,tem_v,self.ps.v2,1)
        self.scalar_multiply(0.5,self.ps.v2,self.ps.v2,1)
        self.Voronoi3_calculate_scalar_gradient(self.ps.v2,self.ps.v2_grad,True,6)
        self.minus_previous_pressure(prev_grad,self.ps.v2_grad)

    def Voronoi3_velocity_divergence_free_solve_CG(
            self,
            method_type,
            select=0):
        # two method to be selected
        # 0. non-ierative
        # 1. iterative
        print("for divergence, use coupling method",select,f"note, self.ps.boundary_set_manual:{self.ps.boundary_set_manual}")
        print("self.ps.compare_experiment",self.ps.compare_experiment)
        if(self.ps.compare_experiment==0):

            self.minus(self.ps.v,self.ps.long_v,self.ps.diff_v,1)
            if(self.ps.boundary_set_manual==0):
                if(select==0):
                    self.Voronoi3_calculate_scalar_gradient(self.ps.acc_p,self.ps.tem_pressure_grad,True,6)
                    self.multiply_matrix_transpose(self.ps.dv,self.ps.tem_v,self.ps.v2_grad,1)
                    self.minus_previous_pressure(self.ps.tem_pressure_grad,self.ps.v2_grad)
            else:
                self.assign(self.ps.long_v,self.ps.v,1)
        begin_error=self.compute_divergence_velocity_error(4,0,False)
        print("before voronoi:",begin_error)
        if(self.ps.boundary_set_manual==0):
            self.Voronoi3_calculate_pre_conditioner()
        else:
            self.ignore_boundary_pre_conditioner()
        for i in range(1):
            if(select==1 and self.ps.boundary_set_manual==0 and self.ps.compare_experiment==0):
                self.Voronoi3_calculate_scalar_gradient(self.ps.acc_p,self.ps.tem_pressure_grad,True,6)
                self.calculate_grad_dv_and_minus(self.ps.tem_v,self.ps.tem_pressure_grad)
            only_element=1 # only_element==1 means only fluid is calculated
            if(self.ps.debug==1):
                print("outer loop:",i,"before voronoi:",self.compute_divergence_velocity_error(4,0,False))
            if(self.ps.compare_experiment==0):
                if(self.ps.boundary_set_manual==0):
                    self.ps.pressure.fill(0)
                else:
                    if(i==0):
                        self.assign(self.ps.acc_p_use,self.ps.pressure,1)
                    else:
                        self.ps.pressure.fill(0)
            else:
                self.ps.pressure_grad.fill(0)
            self.calculate_vector_divergence(4,self.ps.v,self.ps.div,False)
            self.CG_iter(
                self.ps.CG_Jaccobi_pre,
                self.Voronoi3_calculate_scalar_laplace,
                self.ps.pressure,
                self.ps.div,
                self.ps.CG_residual,
                self.ps.CG_z,
                self.ps.CG_p,
                self.ps.CG_tem1,
                self.ps.CG_tem2,
                400,
                1e-20,
                True,
                this_time=i
            )
            if(method_type==1):
                if(self.ps.boundary_set_manual==0):
                    self.add(self.ps.pressure,self.ps.acc_p,self.ps.acc_p,only_element)
                else:
                    if(i==0):
                        self.assign(self.ps.pressure,self.ps.acc_p,only_element)
                    else:
                        self.add(self.ps.pressure,self.ps.acc_p,self.ps.acc_p,only_element)
            boundary_type=6
            self.Voronoi3_calculate_scalar_gradient(self.ps.pressure,self.ps.pressure_grad,True,boundary_type)
            self._divergence_pressure_project_v(False)
            if(self.ps.debug==1):
                print("outer loop:",i,"after voronoi:",self.compute_divergence_velocity_error(4,0,False))
            if(select==1 and self.ps.boundary_set_manual==0 and self.ps.compare_experiment==0):
                self.assign(self.ps.v,self.ps.tem_v,1)
        print("after voronoi:",self.compute_divergence_velocity_error(4,0,False))
        if(self.ps.boundary_set_manual==0):
            self.add_v2()


    @ti.kernel
    def add_v2(self):
        for I in ti.grouped(self.ps.x):
            vel=self.ps.tem_v[I]
            self.ps.acc_p[I]+=-0.5*self.ps.dt[None]*vel.dot(vel)

    def Voronoi3_velocity_divergence_free_solve_CG_test(self):
        m_iterations_v=0
        print("before voronoi:",self.compute_divergence_velocity_error(4,0,False))
        self.ps.pressure.fill(0)
        self.ps.pressure_grad.fill(0)
        self.calculate_vector_divergence(4,self.ps.v,self.ps.div,False)
        self.Jacobi_Preconditioner(self.ps.CG_Jaccobi_pre,self.Voronoi3_calculate_diagnal)
        self.CG_iter(
            self.ps.CG_Jaccobi_pre,
            self.Voronoi3_calculate_scalar_laplace,
            self.ps.pressure,
            self.ps.div,
            self.ps.CG_residual,
            self.ps.CG_p,
            self.ps.CG_tem1,
            self.ps.CG_tem2,
            1,
            1e-10,
            True
        )
        self.Voronoi3_calculate_scalar_gradient(self.ps.pressure,self.ps.pressure_grad,True)
        self._divergence_pressure_project_v(False)
        print("after voronoi:",self.compute_divergence_velocity_error(4,0,False))


###################################################
##  Not callable
##################################################
