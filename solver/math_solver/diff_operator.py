import taichi as ti
from solver.math_solver.different_diff_scheme.voronoi2_diff import Voronoi2_Diff_Operator
from solver.math_solver.different_diff_scheme.voronoi3_diff import Voronoi3_Diff_Operator

# Discretisation ids used throughout the solver ("method" arguments):
#   3 -> Voronoi2 operators, 4 -> Voronoi3 operators.
METHOD_NAME = {3: "Voronoi2", 4: "Voronoi3"}


@ti.data_oriented
class Diff_Operator(Voronoi2_Diff_Operator, Voronoi3_Diff_Operator):
    """Differential operators on the Voronoi diagram: geometry pre-computation and grad / div / Laplace."""

    def __init__(self, particle_system, density_0):
        Voronoi2_Diff_Operator.__init__(self, particle_system, density_0)
        Voronoi3_Diff_Operator.__init__(self, particle_system, density_0)

    def pre_calculation(self, method):
        print("pre_calculation method:", METHOD_NAME[method])
        if method == 3:
            self.Voronoi2_pre_calculation()
        elif method == 4:
            self.Voronoi3_pre_calculation()

    def calculate_vector_gradient(self, method: int, raw_data: ti.template(), result_data: ti.template(), verbose: bool, boundary_type=3):
        print("self.ps.edge_number", self.ps.edge_number)
        if method == 3:
            self.Voronoi2_calculate_vector_gradient(raw_data, result_data, verbose, boundary_type)
        elif method == 4:
            self.Voronoi3_calculate_vector_gradient(raw_data, result_data, verbose, boundary_type)

    def calculate_vector_divergence(self, method: int, raw_data: ti.template(), result_data: ti.template(), verbose: bool):
        if method == 3:
            self.Voronoi2_calculate_vector_divergence(raw_data, result_data, verbose)
        elif method == 4:
            self.Voronoi3_calculate_vector_divergence(raw_data, result_data, verbose)

    def calculate_scalar_gradient(self, method: int, raw_data: ti.template(), result_data: ti.template(), verbose: bool):
        if method == 3:
            self.Voronoi2_calculate_scalar_gradient(raw_data, result_data, verbose)
        elif method == 4:
            self.Voronoi3_calculate_scalar_gradient(raw_data, result_data, verbose)

    def calculate_scalar_laplace(self, method: int, raw_data: ti.template(), result_data: ti.template(), verbose: bool):
        if method == 3:
            self.Voronoi2_calculate_scalar_laplace(raw_data, result_data, verbose)
        elif method == 4:
            self.Voronoi3_calculate_scalar_laplace(raw_data, result_data, verbose)

    def calculate_vector_laplace(self, method: int, raw_data: ti.template(), result_data: ti.template(), verbose: bool):
        if method == 3:
            self.Voronoi2_calculate_vector_laplace(raw_data, result_data, verbose)
        elif method == 4:
            self.Voronoi3_calculate_vector_laplace(raw_data, result_data, verbose)

    def compute_divergence_velocity_error(self, method: int, sub_method: int, verbose: bool) -> float:
        self.calculate_vector_divergence(method, self.ps.v, self.ps.div_error, verbose)
        return self._compute_divergence_velocity_test_error(sub_method)
