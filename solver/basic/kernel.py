import taichi as ti
import numpy as np
from solver.basic.math import Math
from solver.basic.CG import CG_Solver
@ti.data_oriented
class Kernel(Math):
    def __init__(self, particle_system):
        Math.__init__(self,particle_system)
        CG_Solver.__init__(self,particle_system)
        self.ps = particle_system

    @ti.func
    def kernel(self,r_norm,select):
        result=0.0
        if(select==0):
            result = self._cubic_kernel(r_norm)
        elif(select==1):
            result =  self._corrected_cubic_kernel(r_norm)
        elif(select==2):
            result =self._quartic_kernel(r_norm)
        return result

    @ti.func
    def kernel_derivative(self, r,select):
        result = ti.Vector([0.0 for _ in range(self.ps.dim)])
        if(select==0):
            result = self._cubic_kernel_derivative(r)
        elif(select==1):
            result =self._corrected_cubic_kernel_derivative(r)
        elif(select==2):
            print("Not Implemement")
        return result

    @ti.func
    def _quartic_kernel(self,r_norm):
        h = self.ps.support_radius
        h = r_norm/h
        h2=h*h
        h3=h2*h
        h4=h3*h
        res=0.0
        if(h<=1):
            res=1-6*h2+8*h3-3*h4
        return res

    @ti.func
    def _cubic_kernel(self, r_norm):
        res = ti.cast(0.0, ti.f32)
        h = self.ps.support_radius
        # value of cubic spline smoothing kernel
        k = 1.0
        if self.ps.dim == 1:
            k = 4 / 3
        elif self.ps.dim == 2:
            k = 40 / 7 / np.pi
        elif self.ps.dim == 3:
            k = 8 / np.pi
        k /= h ** self.ps.dim
        q = r_norm / h
        if q <= 1.0:
            if q <= 0.5:
                q2 = q * q
                q3 = q2 * q
                res = k * (6.0 * q3 - 6.0 * q2 + 1)
            else:
                res = k * 2 * ti.pow(1 - q, 3.0)
        return res

    @ti.func
    def _cubic_kernel_derivative(self, r):
        h = self.ps.support_radius
        # derivative of cubic spline smoothing kernel
        k = 1.0
        if self.ps.dim == 1:
            k = 4 / 3
        elif self.ps.dim == 2:
            k = 40 / 7 / np.pi
        elif self.ps.dim == 3:
            k = 8 / np.pi
        k = 6. * k / h ** self.ps.dim
        r_norm = r.norm()
        q = r_norm / h
        res = ti.Vector([0.0 for _ in range(self.ps.dim)])
        if r_norm > 1e-5 and q <= 1.0:
            grad_q = r / (r_norm * h)
            if q <= 0.5:
                res = k * q * (3.0 * q - 2.0) * grad_q
            else:
                factor = 1.0 - q
                res = k * (-factor * factor) * grad_q
        return res

    @ti.func
    def _corrected_cubic_kernel(self, r_norm):
        # corrected cubic spline kernel, see "Improvement on stress instability in smoothed particle hydrodynamics"
        res = ti.cast(0.0, ti.f32)
        h = self.ps.support_radius/2
        # value of cubic spline smoothing kernel
        k = 1.0
        if self.ps.dim == 1:
            k = 1 / 6
        elif self.ps.dim == 2:
            k = 5 / 14 / np.pi
        elif self.ps.dim == 3:
            k = 1/4 / np.pi
        k /= h ** self.ps.dim
        q = r_norm / h
        if q <= 2.0:
            if q <= 1:
                q13 = (1-q)*(1-q)*(1-q)
                q23 = (2-q)*(2-q)*(2-q)
                res = k * (q23-q13*4)
            else:
                q23 = (2-q)*(2-q)*(2-q)
                res = k * q23
        return res

    @ti.func
    def _corrected_cubic_kernel_derivative(self, r):
        h = self.ps.support_radius/2
        # derivative of cubic spline smoothing kernel
        k = 1.0
        k = 1.0
        if self.ps.dim == 1:
            k = 1 / 6
        elif self.ps.dim == 2:
            k = 5 / 14 / np.pi
        elif self.ps.dim == 3:
            k = 1/4 / np.pi
        k /= h ** self.ps.dim
        r_norm = r.norm()
        q = r_norm / h
        res = ti.Vector([0.0 for _ in range(self.ps.dim)])
        if r_norm > 1e-5 and q <= 2:
            grad_q = r / (r_norm * h)
            if q <= 1:
                res = k * (-3*(2-q)*(2-q)+12*(q-1)*(q-1)) * grad_q
            else:
                res = k * (-3*(2-q)*(2-q)) * grad_q
        return res
