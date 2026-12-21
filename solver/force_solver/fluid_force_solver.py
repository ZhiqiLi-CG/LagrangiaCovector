import taichi as ti
from solver.math_solver.diff_operator import METHOD_NAME
from solver.force_solver.different_fluid_force_scheme.voronoi2_fluid_force import Voronoi2_Fluid_Force
from solver.force_solver.different_fluid_force_scheme.voronoi3_fluid_force import Voronoi3_Fluid_Force


@ti.data_oriented
class Fluid_Force_Solver(Voronoi2_Fluid_Force, Voronoi3_Fluid_Force):
    """Non-pressure forces (gravity)."""

    def __init__(self, particle_system, density_0, surface_tension, viscosity):
        Voronoi2_Fluid_Force.__init__(self, particle_system, density_0, surface_tension, viscosity)
        Voronoi3_Fluid_Force.__init__(self, particle_system, density_0, surface_tension, viscosity)

    def compute_fluid_non_pressure_forces(self, method):
        print("compute_fluid_non_pressure_forces method:", METHOD_NAME[method])
        if method == 3:
            self.Voronoi2_compute_fluid_non_pressure_forces()
        elif method == 4:
            self.Voronoi3_compute_fluid_non_pressure_forces()
