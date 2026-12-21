import taichi as ti
from solver.math_solver.diff_operator import METHOD_NAME
from solver.divergence_free_solver.different_divergence_free_scheme.voronoi2_divergence_free import Voronoi2_Divergece_Free
from solver.divergence_free_solver.different_divergence_free_scheme.voronoi3_divergence_free import Voronoi3_Divergece_Free


@ti.data_oriented
class Divergece_Free(Voronoi2_Divergece_Free, Voronoi3_Divergece_Free):
    """Pressure projection (conjugate gradient on the Voronoi Laplacian)."""

    def __init__(self, particle_system, density_0, dt, lax, epsilon):
        Voronoi2_Divergece_Free.__init__(self, particle_system, density_0, dt, lax, epsilon)
        Voronoi3_Divergece_Free.__init__(self, particle_system, density_0, dt, lax, epsilon)

    def velocity_divergence_free_solve(self, method, all_method_type, test=False, select=0):
        print("velocity_divergence_free_solve method:", METHOD_NAME[method])
        if method == 3:
            if test:
                self.Voronoi2_velocity_divergence_free_solve_CG_test()
            else:
                self.Voronoi2_velocity_divergence_free_solve_CG(all_method_type, select=select)
        elif method == 4:
            if test:
                self.Voronoi3_velocity_divergence_free_solve_CG_test()
            else:
                self.Voronoi3_velocity_divergence_free_solve_CG(all_method_type, select=select)

    @ti.kernel
    def divergence_free_add_noise(self, scale_x: float, scale_v: float):
        for p_i in ti.grouped(self.ps.v):
            if self.ps.is_dynamic[p_i]:
                self.ps.v[p_i] = self.ps.v[p_i] + ti.Vector([ti.random(ti.f64) * scale_v, ti.random(ti.f64) * scale_v])
                self.ps.x[p_i] = self.ps.x[p_i] + ti.Vector([ti.random(ti.f64) * scale_x, ti.random(ti.f64) * scale_x])
            else:
                self.ps.v[p_i][0], self.ps.v[p_i][1] = 0, 0
