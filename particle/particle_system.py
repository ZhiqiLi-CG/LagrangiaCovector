import taichi as ti
import numpy as np
from functools import reduce
from particle.config_builder import SimConfig
from particle.scan_single_buffer import parallel_prefix_sum_inclusive_inplace
from peripheral.scene_init import INIT_SCENE
from solver.particle_solver.covector_particle_solver import Covector_Particle_Solver


@ti.data_oriented
class ParticleSystem:
    def __init__(self,config_path:str,config: SimConfig, backend="gpu"):
        self.cfg = config
        self.backend=backend
        self.total_time = ti.field(float, shape=())
        self.total_time[None]=0.0

#=====================================================================#
#======================== 1. Domain setting ==========================#
#=====================================================================#
        self.compare_experiment=  self.cfg.get_cfg("compare_experiment")
        if(self.compare_experiment is None):
            self.compare_experiment=0
        self.domain_start = np.array([0.0, 0.0, 0.0])
        self.domain_start = np.array(self.cfg.get_cfg("domainStart"))
        self.domain_end = np.array([1.0, 1.0, 1.0])
        self.domain_end = np.array(self.cfg.get_cfg("domainEnd"))
        self.domain_size = self.domain_end - self.domain_start
        self.dim = len(self.domain_size)
        print("self.dim==2",self.dim==2)
        print("self.dim==3",self.dim==3)
        assert self.dim > 1
        self.particle_radius = 0.01  # particle radius
        self.particle_radius = self.cfg.get_cfg("particleRadius")
        self.particle_diameter = 2 * self.particle_radius

        self.ghost_point_support_ratio = self.cfg.get_cfg("ghost_point_support_ratio")
        if(self.ghost_point_support_ratio is None):
            self.ghost_point_support_ratio=1
        self.support_radius =  self.particle_radius *self.ghost_point_support_ratio  # support radius
        self.m_V0 = 1 * self.particle_diameter ** self.dim
        self.particle_num = ti.field(int, shape=())
        self.surface_tension = 0
        self.viscosity=0.05

        # Grid related properties
        self.grid_size = self.support_radius
        self.padding = self.grid_size
        self.domain_grid_number,self.grid_num=self.compute_cube_particle_num(self.domain_start, self.domain_end,self.support_radius)
        self.grid_num_vec=ti.Vector.field(self.dim,int,shape=())
        self.grid_num_vec[None]=ti.Vector(self.grid_num)
        self.grid_points=ti.Vector.field(n=self.dim,dtype=float, shape=self.domain_grid_number)
        self.grid_points_near_points=ti.Vector.field(n=self.dim,dtype=float, shape=self.domain_grid_number)
        self.grid_points_mark=ti.field(dtype=int, shape=self.domain_grid_number)
        self.grid_points_near_index=ti.field(dtype=int, shape=self.domain_grid_number)
        grid_points_np,check_number=self.set_grid_points(
            self.domain_start,
            self.domain_size,
            self.support_radius
        )
        grid_points_np+=np.array([self.grid_size/2 for i in range(self.dim)])
        assert(check_number==self.domain_grid_number,"different method calculate gird size must equal")
        self.grid_points.from_numpy(grid_points_np)
        self.cfl=self.cfg.get_cfg("cfl")
        if(self.cfl is None):
            self.cfl=1.0
        # Material
        self.ghost_point_inner = self.cfg.get_cfg("ghost_point_inner")
        if(self.ghost_point_inner is None):
            self.ghost_point_inner=2

        self.ghost_point_thick = self.cfg.get_cfg("ghost_point_thick")
        if(self.ghost_point_thick is None):
            self.ghost_point_thick=8

        self.free_surface_inner= self.ghost_point_inner
        self.free_surface_thickness=self.ghost_point_thick
        self.material_solid = 0
        self.material_fluid = 1
        self.material_air = 2
        self.material_static_solid=3
        self.material_unsed=4
        self.is_remove_particle=1
        self.not_remove_particle=0

        # Simulation method
        self.solver_type = self.cfg.get_cfg("simulationMethod")
        self.flow_map_calculation=self.cfg.get_cfg("flow_map_calculation")
        self.solver_sub_type = self.cfg.get_cfg("simulationSubMethod")
        self.debug=self.cfg.get_cfg("debug")
        self.position_corrected_type=self.cfg.get_cfg("position_corrected")
        self.surface_thick=self.cfg.get_cfg("surface_thick")
        self.reset_max_step=self.cfg.get_cfg("flowmap_length")
        self.select_surface_coupling=self.cfg.get_cfg("select_surface_coupling")
        self.random_range=self.cfg.get_cfg("random_range")
        reserve_particle_num=self.cfg.get_cfg("reserve_particle_num")
        max_edge_vertices_number=self.cfg.get_cfg("max_edge_vertices_number")
        self.boundary_set_manual=self.cfg.get_cfg("boundary_set_manual")
        if(self.boundary_set_manual is None):
            self.boundary_set_manual=0
        if(max_edge_vertices_number is None):
            max_edge_vertices_number=40
        if(reserve_particle_num is None):
            reserve_particle_num=300000
        if(self.random_range is None):
            self.random_range=0.3
        if(self.reset_max_step is None):
            self.reset_max_step= 5
        if(self.select_surface_coupling is None):
            self.select_surface_coupling=0
        if(self.solver_sub_type is None):
            self.solver_sub_type=0
        if(self.debug is None):
            self.debug=0
        if(self.position_corrected_type is None):
            self.position_corrected_type=0
        if(self.surface_thick is None):
            self.surface_thick=3
#=====================================================================#
#==================== 2. articles and its number =====================#
#=====================================================================#

        self.object_collection = dict()

        #### Process Fluid Blocks ####
        fluid_blocks = self.cfg.get_fluid_blocks()
        fluid_particle_num = 0
        for fluid in fluid_blocks:
            diameter=self.particle_radius*2
            if("self_radius" in fluid):
                diameter=fluid["self_radius"]*2
            particle_num,_ = self.compute_cube_particle_num(fluid["start"], fluid["end"],diameter)
            fluid["particleNum"] = particle_num
            self.object_collection[fluid["objectId"]] = fluid
            fluid_particle_num += particle_num

        rigid_particle_num = 0   # the examples have no mesh-based rigid bodies; solids are particle blocks

        self.dt = ti.field(float, shape=())
        self.fluid_particle_num = ti.field(int, shape=())
        self.fluid_particle_num[None] = fluid_particle_num
        self.air_particle_num = ti.field(int, shape=())
        self.air_particle_num[None] = 0
        self.solid_particle_num = ti.field(int, shape=())
        self.solid_particle_num[None] = rigid_particle_num
        self.reserve_particle_num=reserve_particle_num
        self.particle_max_num = self.fluid_particle_num[None] + self.air_particle_num[None]+self.solid_particle_num[None]+self.reserve_particle_num
        self.particle_actual_num = ti.field(int, shape=())
        self.particle_actual_num[None] = self.fluid_particle_num[None] + self.air_particle_num[None]+self.solid_particle_num[None]


        print(f"Current particle num: {self.particle_num[None]}, Particle max num: {self.particle_max_num},Reserve num:{self.reserve_particle_num}",
              f"fluid_number:{fluid_particle_num}",f"solid_number:{ rigid_particle_num}"
              )

#=====================================================================#
#==================== 3. Particles and its attribute =================#
#=====================================================================#
        # ============================ for normal simulation =================== #
        # particle for charge
        # 1 for fluid, 2 for air, 0 for solid, 3 for unused
        self.points_near_index= ti.field(dtype=int, shape=self.particle_max_num)
        self.is_dynamic = ti.field(dtype=int, shape=self.particle_max_num)
        self.map_to_fluid_index=ti.field(dtype=int, shape=self.particle_max_num)
        self.is_dynamic_surface_marker = ti.field(dtype=int, shape=self.particle_max_num)
        self.is_dynamic_surface_marker_tem = ti.field(dtype=int, shape=self.particle_max_num)
        self.is_dynamic_solid_marker = ti.field(dtype=int, shape=self.particle_max_num)
        self.is_dynamic_solid_marker_tem = ti.field(dtype=int, shape=self.particle_max_num)

        self.is_dynamic.fill(self.material_unsed)
        self.is_dynamic_buffer = ti.field(dtype=int, shape=self.particle_max_num)
        self.remove_particle=ti.field(dtype=int, shape=self.particle_max_num)
        self.remove_particle_buffer=ti.field(dtype=int, shape=self.particle_max_num)
        # Particle num of each grid
        self.grid_particles_num = ti.field(int, shape=int(np.prod(self.grid_num).item()))
        self.grid_particles_num_all = ti.field(int, shape=int(np.prod(self.grid_num).item()))
        self.grid_particles_fluid_solid_num = ti.field(int, shape=int(np.prod(self.grid_num).item()))
        self.grid_particles_num_temp = ti.field(int, shape=int(np.prod(self.grid_num).item()))
        self.prefix_sum_executor = ti.algorithms.PrefixSumExecutor(self.grid_particles_num.shape[0])

        self.object_id = ti.field(dtype=int, shape=self.particle_max_num)
        self.has_been_surface = ti.field(dtype=int, shape=self.particle_max_num)
        self.has_been_surface_buffer = ti.field(dtype=int, shape=self.particle_max_num)

        self.x = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)

        self.diff_x = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.tem_x = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.corrected_x = ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num)
        self.x_0 = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.x_0_use = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.random_array=ti.field(dtype=float, shape=self.particle_max_num)
        self.random_array_vec=ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.save_v = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.save_acc_p=ti.field(dtype=float, shape=self.particle_max_num)
        self.save_tem_v = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.v = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.diff_v = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.v2 = ti.field(dtype=float, shape=self.particle_max_num)
        self.v2_grad = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.long_v = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.tem_v = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.tem_v_buffer = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.v_0 = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.v_0_use = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.acc_v = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.acc_v_use = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.acc_p = ti.field(dtype=float, shape=self.particle_max_num)
        self.acc_p_use = ti.field(dtype=float, shape=self.particle_max_num)
        self.acceleration = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.m_V = ti.field(dtype=float, shape=self.particle_max_num)
        self.m = ti.field(dtype=float, shape=self.particle_max_num)
        self.density = ti.field(dtype=float, shape=self.particle_max_num)
        self.pressure = ti.field(dtype=float, shape=self.particle_max_num)
        self.color = ti.Vector.field(3, dtype=int, shape=self.particle_max_num)
        self.color_scalar = ti.field(dtype=float, shape=self.particle_max_num)

        self.norm = ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num)
        self.curvature = ti.field(dtype=float, shape=self.particle_max_num)

        self.object_id_buffer = ti.field(dtype=int, shape=self.particle_max_num)
        self.x_buffer = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.x_0_buffer = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.v_buffer = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.v_0_buffer = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.acc_v_buffer = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.acc_p_buffer = ti.field(dtype=float, shape=self.particle_max_num)
        self.acceleration_buffer = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
        self.m_V_buffer = ti.field(dtype=float, shape=self.particle_max_num)
        self.m_buffer = ti.field(dtype=float, shape=self.particle_max_num)
        self.density_buffer = ti.field(dtype=float, shape=self.particle_max_num)
        self.pressure_buffer = ti.field(dtype=float, shape=self.particle_max_num)
        self.color_buffer = ti.Vector.field(3, dtype=int, shape=self.particle_max_num)
        self.color_scalar_buffer = ti.field(dtype=float, shape=self.particle_max_num)

        self.curl = ti.field(dtype=float, shape=self.particle_max_num)
        self.v_scalar=ti.field(dtype=float, shape=self.particle_max_num)
        self.curl_vector = ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num)
        self.div = ti.field(dtype=float, shape=self.particle_max_num)
        self.div_error = ti.field(dtype=float, shape=self.particle_max_num)
        self.pressure_grad = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
        self.tem_tem_pressure_lap = ti.field(dtype=float, shape=self.particle_max_num)
        self.tem_pressure_grad=ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
        self.CG_residual=ti.field(dtype=float, shape=self.particle_max_num)
        self.CG_z=ti.field(dtype=float, shape=self.particle_max_num)
        self.CG_p=ti.field(dtype=float, shape=self.particle_max_num)
        self.CG_tem1=ti.field(dtype=float, shape=self.particle_max_num)
        self.CG_tem2=ti.field(dtype=float, shape=self.particle_max_num)
        self.CG_tem3=ti.Vector.field(n=self.dim,dtype=float, shape=self.particle_max_num)
        self.CG_Jaccobi_pre=ti.field(dtype=float, shape=self.particle_max_num)
        self.CG_Jaccobi_pre1=ti.Vector.field(n=self.dim,dtype=float, shape=self.particle_max_num)
        self.CG_Jaccobi_pre3=ti.Vector.field(n=self.dim,dtype=float, shape=self.particle_max_num)
        self.CG_Jaccobi_pre2=ti.field(dtype=float, shape=self.particle_max_num)

        # Grid id for each particle
        self.grid_ids = ti.field(int, shape=self.particle_max_num)
        self.grid_ids_buffer = ti.field(int, shape=self.particle_max_num)
        self.grid_ids_new = ti.field(int, shape=self.particle_max_num)


        self.dPsi = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)
        self.dPsi_use = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)
        self.dPsi_buffer = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)
        self.dPsi_x = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
        self.dPsi_y = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
        if(self.dim==3):
            self.dPsi_z = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)

        self.dv = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)
        self.dv_buffer = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)

        # ============================ for different simulation method =================== #
        if(self.solver_sub_type==0):
            self.dfsph_factor = ti.field(dtype=float, shape=self.particle_max_num)
            self.density_adv = ti.field(dtype=float, shape=self.particle_max_num)
            self.dfsph_factor_buffer = ti.field(dtype=float, shape=self.particle_max_num)
            self.density_adv_buffer = ti.field(dtype=float, shape=self.particle_max_num)
        else:
            self.dfsph_factor = ti.field(dtype=float, shape=1)
            self.density_adv = ti.field(dtype=float, shape=1)
            self.dfsph_factor_buffer = ti.field(dtype=float, shape=1)
            self.density_adv_buffer = ti.field(dtype=float, shape=1)

        if(self.solver_sub_type==1):
            self.mls_B = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            self.mls_C = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            self.mls_denom = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)
            self.mls_number = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)
            self.mls_label = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)

            self.mls_half_label = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            self.pressure_tem = ti.field(dtype=float, shape=self.particle_max_num)

        if(self.solver_sub_type==2 or self.solver_sub_type==3 or self.solver_sub_type==4):
            self.edge_cell_ratio=8
            self.boundary_point_detect=ti.field(dtype=int, shape=self.particle_max_num)
            self.outer_point_detect=ti.field(dtype=int, shape=self.particle_max_num)
            self.vor_vertices=ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num*self.edge_cell_ratio)
            self.vor_points=ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
            self.vor_bad_cell=ti.field(dtype=int, shape=self.particle_max_num)

            if(self.dim==2):
                self.vor_edge_vertice=ti.Vector.field(2, dtype=int, shape=self.particle_max_num*self.edge_cell_ratio)
            elif(self.dim==3):
                self.max_edge_vertices_number=max_edge_vertices_number
                self.vor_edge_vertice=ti.Vector.field(self.max_edge_vertices_number, dtype=int, shape=self.particle_max_num*self.edge_cell_ratio)
                self.vor_edge_vertice_number=ti.field(dtype=int, shape=self.particle_max_num*self.edge_cell_ratio)
                self.edge_center_tem=ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num*self.edge_cell_ratio)
            else:
                raise NotImplementedError

            self.vor_edge_position=ti.Vector.field(2, dtype=int, shape=self.particle_max_num*self.edge_cell_ratio)
            self.vor_edge_area=ti.field(dtype=float, shape=self.particle_max_num*self.edge_cell_ratio)
            self.vor_edge_center=ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num*self.edge_cell_ratio)
            self.vor_edge_norm=ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num*self.edge_cell_ratio)
            self.vor_regions_volume=ti.field(dtype=float, shape=self.particle_max_num)
            self.vor_center=ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num)
            self.vor_regions_vertices_number=ti.field(dtype=int, shape=self.particle_max_num)
            self.edge_number=ti.field(int, shape=())
            self.Voronoi_tem1=ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num)
            self.Voronoi_tem2=ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num)
            self.Voronoi_tem3=ti.Matrix.field(self.dim,self.dim,dtype=float, shape=self.particle_max_num)
            self.velocity_laplace=ti.Vector.field(self.dim,dtype=float, shape=self.particle_max_num)

        if(self.solver_sub_type==2):
            self.mls_label_voronoi = ti.Matrix.field(n=self.dim+1,m=self.dim+1, dtype=float, shape=self.particle_max_num)
            self.edge_velocity=ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num*self.edge_cell_ratio)

        if(self.position_corrected_type==1):
            self.vor_point_point=ti.Vector.field(10, dtype=int, shape=self.particle_max_num)
            self.vor_point_edge_begin=ti.Vector.field(10, dtype=int, shape=self.particle_max_num)
            self.vor_point_edge_end=ti.Vector.field(10, dtype=int, shape=self.particle_max_num)
            self.vor_point_edge_number=ti.field(dtype=int, shape=self.particle_max_num)
            self.vor_point_edge_sort=ti.Vector.field(10,dtype=int, shape=self.particle_max_num)
            self.vor_Via=ti.Vector.field(10,dtype=float, shape=self.particle_max_num)
            self.vor_dia_x=ti.Vector.field(10,dtype=float, shape=self.particle_max_num)
            self.vor_dia_y=ti.Vector.field(10,dtype=float, shape=self.particle_max_num)
            self.vor_used=ti.Vector.field(10,dtype=int, shape=self.particle_max_num)
        # ============================ for trajectory ============================ #
        if(self.flow_map_calculation==2 or self.flow_map_calculation==3):
            self.traj_length=10
            self.traj_now_length=0
            self.traj_index = ti.field(dtype=int, shape=self.particle_max_num)
            self.traj_back_index = ti.field( dtype=float, shape=self.particle_max_num)
            self.traj_index_buffer = ti.field(dtype=int, shape=self.particle_max_num)
            self.x_0_traj = ti.Vector.field(self.dim*self.traj_length, dtype=float, shape=self.particle_max_num)
            self.x_0_traj_buffer = ti.Vector.field(self.dim*self.traj_length, dtype=float, shape=self.particle_max_num)
            self.v_0_traj = ti.Vector.field(self.dim*self.traj_length, dtype=float, shape=self.particle_max_num)
            self.v_0_traj_buffer = ti.Vector.field(self.dim*self.traj_length, dtype=float, shape=self.particle_max_num)
            self.acc_v_traj = ti.Vector.field(self.dim*self.traj_length, dtype=float, shape=self.particle_max_num)
            self.acc_v_traj_buffer = ti.Vector.field(self.dim*self.traj_length, dtype=float, shape=self.particle_max_num)
            self.acc_p_traj = ti.Vector.field(self.traj_length, dtype=float, shape=self.particle_max_num)
            self.acc_p_traj_buffer = ti.Vector.field(self.traj_length, dtype=float, shape=self.particle_max_num)
            self.dPsi_traj = ti.Matrix.field(n=self.dim,m=self.dim*self.traj_length, dtype=float, shape=self.particle_max_num)
            self.dPsi_traj_buffer = ti.Matrix.field(n=self.dim,m=self.dim*self.traj_length, dtype=float, shape=self.particle_max_num)
        else:
            self.traj_index = ti.field(dtype=int, shape=1)
            self.traj_back_index = ti.field( dtype=float, shape=1)
            self.traj_index_buffer = ti.field(dtype=int, shape=1)
            self.traj_back_index_buffer = ti.field( dtype=float, shape=self.particle_max_num)
            self.x_0_traj = ti.Vector.field(1, dtype=float, shape=1)
            self.x_0_traj_buffer = ti.Vector.field(1, dtype=float, shape=1)
            self.v_0_traj = ti.Vector.field(1, dtype=float, shape=1)
            self.v_0_traj_buffer = ti.Vector.field(1, dtype=float, shape=1)
            self.acc_v_traj = ti.Vector.field(1, dtype=float, shape=1)
            self.acc_v_traj_buffer = ti.Vector.field(1, dtype=float, shape=1)
            self.acc_p_traj = ti.Vector.field(1, dtype=float, shape=1)
            self.acc_p_traj_buffer = ti.Vector.field(1, dtype=float, shape=1)
            self.dPsi_traj = ti.Matrix.field(n=1,m=1, dtype=float, shape=1)
            self.dPsi_traj_buffer = ti.Matrix.field(n=1,m=1, dtype=float, shape=1)


        # ======================= for debug ===============================#
        if(self.debug==1):
            self.dPsi_self_x = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            self.dPsi_self_y = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            if(self.dim==3):
                self.dPsi_self_z = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            self.dPsi_tem_x = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            self.dPsi_tem_y = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            if(self.dim==3):
                self.dPsi_tem_z = ti.Vector.field(n=self.dim, dtype=float, shape=self.particle_max_num)
            self.dPsi_self = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)
            self.dPsi_div_self = ti.field(dtype=float, shape=self.particle_max_num)
            self.dPsi_div_self2 = ti.field(dtype=float, shape=self.particle_max_num)
            self.dPsi_div_self3 = ti.field(dtype=float, shape=self.particle_max_num)
            self.dPsi_div_self4 = ti.field(dtype=float, shape=self.particle_max_num)
            self.x2 = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
            self.x3 = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)
            self.x4 = ti.Vector.field(self.dim, dtype=float, shape=self.particle_max_num)

            self.dPsi_tem = ti.Matrix.field(n=self.dim,m=self.dim, dtype=float, shape=self.particle_max_num)

#=====================================================================#
#==================== 4. Initialize particles ========================#
#=====================================================================#
        scene_name=self.cfg.get_cfg("scene_name")
        print(scene_name)
        INIT_SCENE[scene_name].init(config_path)
        if(self.dim==2):
            velocity_map=INIT_SCENE[scene_name].init_velocity_2D
        else:
            velocity_map=INIT_SCENE[scene_name].init_velocity_3D
        color_map=INIT_SCENE[scene_name].init_color
        dynamic_map=INIT_SCENE[scene_name].init_state
        self.boundary_check_map=INIT_SCENE[scene_name].boundary_check
        self.remove_mark_map=INIT_SCENE[scene_name].remove_mark
        self.boundary_correction_map=INIT_SCENE[scene_name].boundary_correction
        self.boundary_set_manual_map=INIT_SCENE[scene_name].boundary_set_manual
        self.remove_dynamic_particle_map=INIT_SCENE[scene_name].remove_dynamic_particle
        self.update_boundary_corner_map=INIT_SCENE[scene_name].update_boundary_corner
        if(self.dim==3):
            self.solid_move_velocity_map=INIT_SCENE[scene_name].solid_move_velocity_3D
        else:
            self.solid_move_velocity_map=INIT_SCENE[scene_name].solid_move_velocity_2D
        if(self.dim==3):
            self.fluid_velocity_manual_map=INIT_SCENE[scene_name].set_fluid_velocity_manual_3D
        else:
            self.fluid_velocity_manual_map=INIT_SCENE[scene_name].set_fluid_velocity_manual_2D
        # Fluid block
        print("begin init particles")
        for fluid in fluid_blocks:
            obj_id = fluid["objectId"]
            offset = np.array(fluid["translation"])
            start = np.array(fluid["start"]) + offset
            end = np.array(fluid["end"]) + offset
            scale = np.array(fluid["scale"])
            density = fluid["density"]
            if("self_radius" in fluid):
                radius=fluid["self_radius"]
            else:
                radius=self.particle_radius
            self.add_cube_parallel(object_id=obj_id,
                          lower_corner=start,
                          cube_size=(end-start)*scale,
                          radius=radius,
                          diameter=radius*2,
                          density=density,
                          pressure=0,
                          velocity_map=velocity_map,
                          color_map=color_map,
                          dynamic_map=dynamic_map) # 1 indicates fluid
        self.compute_all_number()
        self.free_surface_sampling_and_initialize(self.free_surface_inner,self.free_surface_thickness,True,reset_air_particle=True)
        print("finish init particles")
        print("self.fluid_particle_num",self.fluid_particle_num[None])
        print("self.air_particle_num",self.air_particle_num[None])
        print("self.solid_particle_num",self.solid_particle_num[None])
        print("self.particle_actual_num",self.particle_actual_num[None])
        print("self.particle_max_num",self.particle_max_num)

#=====================================================================#
#====================== Callable Function  ===========================#
#=====================================================================#
    def build_solver(self):
        testCase = self.cfg.get_cfg("testCase")
        if(testCase is None):
            testCase=0
        if self.solver_type == 1:
            return Covector_Particle_Solver(self,self.solver_sub_type,self.flow_map_calculation,self.position_corrected_type,testCase)
        else:
            raise NotImplementedError(f"Solver type {self.solver_type} has not been implemented.")

    def set_grid_points(
        self,
        lower_corner,
        cube_size,
        diameter
    ):

        num_dim = []
        for i in range(self.dim):
            num_dim.append(
                np.arange(lower_corner[i], lower_corner[i]+ cube_size[i],
                        diameter))
        num_new_particles = reduce(lambda x, y: x * y,
                                   [len(n) for n in num_dim])

        new_positions = np.array(np.meshgrid(*num_dim,
                                             sparse=False,
                                             indexing='ij'),
                                 dtype=np.float32)
        new_positions = new_positions.reshape(-1,
                                              reduce(lambda x, y: x * y, list(new_positions.shape[1:]))).transpose()

        print("new_positions,num_new_particles",new_positions.shape,num_new_particles)
        return new_positions,num_new_particles

    def add_cube_parallel(
        self,
        object_id,
        lower_corner,
        cube_size,
        radius,
        diameter,
        #material,
        density=None,
        pressure=None,
        velocity_map=None,
        color_map=None,
        dynamic_map=None
    ):
        if(velocity_map is None or color_map is None or dynamic_map is None or density is None ):
            raise NotImplementedError
        if(pressure is None):
            pressure=0

        new_positions,num_new_particles=self.set_grid_points(lower_corner,cube_size,diameter)
        new_positions+=np.random.rand(num_new_particles,self.dim)*radius*self.random_range
        self.tem_new_positions=ti.Vector.field(n=self.dim,dtype=float,shape=(new_positions.shape[0],))
        self.tem_new_positions.from_numpy(new_positions)
        self.add_cube_parallel_kernel(
            self.particle_num[None],
            self.particle_num[None]+num_new_particles,
            object_id,
            self.tem_new_positions,
            velocity_map,
            density,
            pressure,
            #material,
            dynamic_map,
            color_map
        )
        self.particle_num[None]+=num_new_particles

    def initialize_particle_system(self,remove=False,countint_sort=True):
        self.update_grid_id(self.grid_particles_num,remove=remove,only_fluid=False,only_fluid_solid=False)
        if(self.backend=="gpu"):
            self.prefix_sum_executor.run(self.grid_particles_num)
        else:
            self.prefix_sum_executor_cpu(self.grid_particles_num)
        if(countint_sort):
            self.counting_sort(remove=remove)
        self.compute_actual_number()


    def compute_cube_particle_num(self, start, end,diameter):
        num_dim = []
        num_dim_num = []
        for i in range(self.dim):
            num_dim.append(
                np.arange(start[i], end[i], diameter))
            num_dim_num.append(num_dim[i].shape[0])
        return reduce(lambda x, y: x * y,
                                   [len(n) for n in num_dim]),np.array(num_dim_num)


    def free_surface_sampling_and_initialize(self,inner_thick_number,air_thick_number,remove_particle_manual=False,reset_air_particle=False):
        if(reset_air_particle):
            # first, remove previous free surface particle
            self.remove_particle.fill(0)
            self.remove_air_particle(remove_particle_manual)
            self.initialize_particle_system(True)
            # then judge air particle
            self.update_grid_id(self.grid_particles_fluid_solid_num,False,False,True)
            self.update_grid_id(self.grid_particles_num,False,True,False)
            self.update_grid_id(self.grid_particles_num_all,False,False,False)
            if(self.backend=="gpu"):
                self.prefix_sum_executor.run(self.grid_particles_num_all)
            else:
                self.prefix_sum_executor_cpu(self.grid_particles_num_all)
            self.grid_points_mark.fill(0)
            self.grid_points_near_index.fill(-1)
            self.points_near_index.fill(-1)
            self.free_surface_judge_kernel(inner_thick_number,air_thick_number)
            # add air particle
            if(self.backend=="gpu"):
                self.prefix_sum_executor.run(self.grid_points_mark)
            else:
                self.prefix_sum_executor_cpu(self.grid_points_mark)
            self.free_surface_add_kernel()
            self.compute_air_number()
            self.compute_all_number()
            # add some neccessary
        else:
            # then remove
            self.update_grid_id(self.grid_particles_fluid_solid_num,False,False,True)
            self.remove_particle.fill(0)
            self.update_grid_id(self.grid_particles_num_all,False,False,False)
            if(self.backend=="gpu"):
                self.prefix_sum_executor.run(self.grid_particles_num_all)
            else:
                self.prefix_sum_executor_cpu(self.grid_particles_num_all)
            self.remove_inner_air_particle(inner_thick_number)
            self.initialize_particle_system(True)
            # find the next near points
            self.points_near_index.fill(-1)
            self.update_grid_id(self.grid_particles_num,False,True,False)
            self.update_grid_id(self.grid_particles_num_all,False,False,False)
            if(self.backend=="gpu"):
                self.prefix_sum_executor.run(self.grid_particles_num_all)
            else:
                self.prefix_sum_executor_cpu(self.grid_particles_num_all)
            self.free_surface_near_find_kernel(air_thick_number*2)

        print("Finish free surface samplling,air number:",self.air_particle_num[None],"solid",self.solid_particle_num[None],"fluid",self.fluid_particle_num[None],"all number",self.particle_actual_num[None])


#=====================================================================#
#====================== Callable Taichi Function  ====================#
#=====================================================================#
    @ti.func
    def pos_to_index(self, pos):
        return (pos / self.grid_size).cast(int)

    @ti.func
    def flatten_grid_index(self, grid_index):
        index=0
        ind,last=int(self.dim-1),1
        coef = ti.Vector.zero(int, self.dim)
        coef[0]=1

        for i in range(self.dim-1):
            coef[int(i+1)]=self.grid_num_vec[None][ind]*last
            ind,last=int(ind-1),self.grid_num_vec[None][ind]*last
        for i in range(self.dim):
            index+=coef[self.dim-1-i]* grid_index[i]
        return index

    @ti.func
    def get_flatten_grid_index(self, pos):
        return self.flatten_grid_index(self.pos_to_index(pos))

    @ti.func
    def for_all_neighbors(self, p_i, task: ti.template(), ret: ti.template()):
        center_cell = self.pos_to_index(self.x[p_i])
        count=0
        for offset in ti.grouped(ti.ndrange(*((-1, 2),) * self.dim)):
            grid_index = self.flatten_grid_index(center_cell + offset)
            for p_j in range(self.grid_particles_num[ti.max(0, grid_index-1)], self.grid_particles_num[grid_index]):
                if p_i[0] != p_j and (self.x[p_i] - self.x[p_j]).norm() < self.support_radius:
                    task(p_i, p_j, ret)
                    count+=1

    @ti.func
    def for_all_neighbors_with_raw(self, p_i, task: ti.template(),raw:ti.template(), ret: ti.template()):
        center_cell = self.pos_to_index(self.x[p_i])
        for offset in ti.grouped(ti.ndrange(*((-1, 2),) * self.dim)):
            grid_index = self.flatten_grid_index(center_cell + offset)
            for p_j in range(self.grid_particles_num[ti.max(0, grid_index-1)], self.grid_particles_num[grid_index]):
                if p_i[0] != p_j and (self.x[p_i] - self.x[p_j]).norm() < self.support_radius:
                    task(p_i, p_j,raw, ret)

    @ti.func
    def points_in_domain(self,pos):
        in_domain=True
        for i in range(self.dim):
            if(pos[i]<self.domain_start[i] or pos[i]>self.domain_end[i]):
                in_domain=False
        return in_domain

    @ti.func
    def is_static_solid(self, p):
        return self.is_dynamic[p] == self.material_static_solid

    @ti.func
    def is_dynamic_solid(self, p):
        return self.is_dynamic[p] == self.material_solid

    @ti.func
    def is_solid(self, p):
        return self.is_dynamic[p] == self.material_static_solid or self.is_dynamic[p] == self.material_solid

    @ti.func
    def is_fluid(self, p):
        return self.is_dynamic[p] == self.material_fluid

    @ti.func
    def is_air(self, p):
        return self.is_dynamic[p] == self.material_air

    @ti.func
    def air_fluid_interface(self, p:int,q:int):
        ans_p,ans_q=-1,-1
        if(self.is_air(p) and self.is_fluid(q)):
            ans_p,ans_q = p,q
        elif(self.is_air(q) and self.is_fluid(p)):
            ans_p,ans_q = q,p
        return ans_p,ans_q

    @ti.func
    def solid_fluid_interface(self, p:int,q:int):
        ans_p,ans_q=-1,-1
        if(self.is_solid(p) and self.is_fluid(q)):
            ans_p,ans_q = p,q
        elif(self.is_solid(q) and self.is_fluid(p)):
            ans_p,ans_q = q,p
        return ans_p,ans_q

    @ti.func
    def fluid_fluid_interface(self,p:int, q:int):
        ans_p,ans_q=-1,-1
        if(self.is_fluid(p) and self.is_fluid(q)):
            ans_p,ans_q = p,q
        return ans_p,ans_q

    @ti.func
    def air_air_interface(self,p:int, q:int):
        ans_p,ans_q=-1,-1
        if(self.is_air(p) and self.is_air(q)):
            ans_p,ans_q = p,q
        return ans_p,ans_q

#=====================================================================#
#====================== UnCallable Kernel  =============================#
#=====================================================================#
    @ti.kernel
    def remove_air_particle(self,remove_particle_manual:bool):
        for I in ti.grouped(self.x):
            if(remove_particle_manual):
                if(self.is_dynamic[I]==self.material_air or self.remove_mark_map(self.x[I],self.object_id[I])):
                    self.remove_particle[I]=self.is_remove_particle
            else:
                if(self.is_dynamic[I]==self.material_air):
                    self.remove_particle[I]=self.is_remove_particle

    @ti.kernel
    def remove_inner_air_particle(self,inner_thick_number:int):
        for I in ti.grouped(self.x):
            if(self.is_dynamic[I]==self.material_air):
                if(self.air_remove_judge_func(self.x[I],inner_thick_number)):
                        self.remove_particle[I]=self.is_remove_particle

    @ti.kernel
    def free_surface_near_find_kernel(self,air_thick_number:int):
        for I in ti.grouped(self.x):
            if(self.is_dynamic[I]==self.material_air):
                near_index=self.air_near_find_func(self.x[I],air_thick_number)
                self.points_near_index[I]=near_index
    @ti.kernel
    def free_surface_judge_kernel(self,inner_thick_number:int,air_thick_number:int):
        for I in ti.grouped(self.grid_points):
            pos=self.grid_points[I]
            near_points=ti.Vector([0.0 for i in range(self.dim)])
            judge,near_points,near_index=self.free_surface_judge_func(pos,inner_thick_number,air_thick_number)
            if(judge):
                self.grid_points_mark[I]=1
                self.grid_points_near_points[I]=near_points
                self.grid_points_near_index[I]=near_index

    @ti.kernel
    def free_surface_add_kernel(self):
        for I in ti.grouped(self.grid_points):
            last_number=0
            if(I[0]!=0):
                last_number=self.grid_points_mark[I[0]-1]
            if(self.grid_points_mark[I]-last_number>0):
                new_I=self.grid_points_mark[I]+self.particle_actual_num[None]-1
                pos=self.grid_points[I]
                near_points=self.grid_points_near_points[I]
                dist=(near_points-pos)
                lij=dist.norm()
                self.x[new_I]=pos
                self.points_near_index[new_I]=self.grid_points_near_index[I]
                self.is_dynamic[new_I]=self.material_air

    @ti.kernel
    def add_cube_parallel_kernel(
            self,
            begin_index:int,
            end_index:int,
            obj_id:int,
            x:ti.template(),
            v_map:ti.template(),
            density:float,
            pressure:float,
            #material:int,
            is_dynamic_map:ti.template(),
            color_map:ti.template()
    ):
        for I in ti.grouped(self.x):
            if(I[0]>=begin_index and I[0]<end_index):
                self.object_id[I] = obj_id
                self.x[I] = x[I[0]-begin_index]
                self.x_0[I] = self.x[I]
                self.v[I] = v_map(self.x[I],self.object_id[I])
                self.v_0[I] = self.v[I]
                self.acc_v[I]=ti.Vector.zero(float, self.dim)
                self.density[I] = density
                self.m_V[I] = self.m_V0
                self.m[I] = self.m_V0 * density
                self.pressure[I] = pressure
                self.is_dynamic[I] = is_dynamic_map(self.x[I],self.object_id[I])
                self.color[I],self.color_scalar[I] = color_map(self.x[I],self.object_id[I])

    @ti.kernel
    def update_grid_id(self,src:ti.template(),remove:bool,only_fluid:bool,only_fluid_solid:bool):
        for I in ti.grouped(src):
            src[I] = 0
        for I in ti.grouped(self.x):
            if(self.is_dynamic[I]!=self.material_unsed):
                if(remove):
                    if(self.remove_particle[I]==0):
                        grid_index = self.get_flatten_grid_index(self.x[I])
                        self.grid_ids[I] = grid_index
                        ti.atomic_add(src[grid_index], 1)
                elif(only_fluid):
                    if(self.is_dynamic[I]==self.material_fluid):
                        grid_index = self.get_flatten_grid_index(self.x[I])
                        self.grid_ids[I] = grid_index
                        ti.atomic_add(src[grid_index], 1)
                elif(only_fluid_solid):
                    if(self.is_dynamic[I]==self.material_fluid or self.is_dynamic[I]==self.material_solid or self.is_dynamic[I]==self.material_static_solid):
                        grid_index = self.get_flatten_grid_index(self.x[I])
                        self.grid_ids[I] = grid_index
                        ti.atomic_add(src[grid_index], 1)
                else:
                    grid_index = self.get_flatten_grid_index(self.x[I])
                    self.grid_ids[I] = grid_index
                    ti.atomic_add(src[grid_index], 1)

        for I in ti.grouped(src):
            self.grid_particles_num_temp[I] = src[I]

    @ti.kernel
    def counting_sort(self,remove:bool):
        for i in range(self.particle_max_num):
            I = self.particle_max_num - 1 - i
            if(self.is_dynamic[I]!=self.material_unsed):
                if(remove==False or (remove== True and self.remove_particle[I]==0)):
                    base_offset = 0
                    if self.grid_ids[I] - 1 >= 0:
                        base_offset = self.grid_particles_num[self.grid_ids[I]-1]
                    self.grid_ids_new[I] = ti.atomic_sub(self.grid_particles_num_temp[self.grid_ids[I]], 1) - 1 + base_offset

        self.remove_particle_buffer.fill(self.is_remove_particle)
        self.is_dynamic_buffer.fill(self.material_unsed)

        for I in ti.grouped(self.grid_ids):
            if(self.is_dynamic[I]!=self.material_unsed):
                if(remove==False or (remove== True and self.remove_particle[I]==self.not_remove_particle)):
                    new_index = self.grid_ids_new[I]
                    self.grid_ids_buffer[new_index] = self.grid_ids[I]
                    self.object_id_buffer[new_index] = self.object_id[I]
                    self.has_been_surface_buffer[new_index] = self.has_been_surface[I]
                    self.x_0_buffer[new_index] = self.x_0[I]
                    self.x_buffer[new_index] = self.x[I]
                    self.v_buffer[new_index] = self.v[I]
                    self.v_0_buffer[new_index] = self.v_0[I]
                    self.acc_v_buffer[new_index] = self.acc_v[I]
                    self.acc_p_buffer[new_index] = self.acc_p[I]
                    self.acceleration_buffer[new_index] = self.acceleration[I]
                    self.m_V_buffer[new_index] = self.m_V[I]
                    self.m_buffer[new_index] = self.m[I]
                    self.density_buffer[new_index] = self.density[I]
                    self.pressure_buffer[new_index] = self.pressure[I]
                    self.color_buffer[new_index] = self.color[I]
                    self.color_scalar_buffer[new_index] = self.color_scalar[I]
                    self.is_dynamic_buffer[new_index] = self.is_dynamic[I]
                    self.remove_particle_buffer[new_index] = self.remove_particle[I]
                    self.dPsi_buffer[new_index] = self.dPsi[I]
                    self.dv_buffer[new_index] = self.dv[I]
                    self.tem_v_buffer[new_index] = self.tem_v[I]

                    if(self.solver_sub_type==0):
                        self.dfsph_factor_buffer[new_index] = self.dfsph_factor[I]
                        self.density_adv_buffer[new_index] = self.density_adv[I]
                    if(self.flow_map_calculation==2 or self.flow_map_calculation==3):
                        self.traj_index_buffer[new_index] = self.traj_index[I]
                        self.x_0_traj_buffer[new_index] = self.x_0_traj[I]
                        self.v_0_traj_buffer[new_index] = self.v_0_traj[I]
                        self.acc_v_traj_buffer[new_index] = self.acc_v_traj[I]
                        self.acc_p_traj_buffer[new_index] = self.acc_p_traj[I]
                        self.dPsi_traj_buffer[new_index] = self.dPsi_traj[I]

        self.remove_particle.fill(self.not_remove_particle)
        self.is_dynamic.fill(self.material_unsed)

        for I in ti.grouped(self.x):
            if(self.is_dynamic_buffer[I]!=self.material_unsed):
                if(remove==False or (remove== True and self.remove_particle_buffer[I]==self.not_remove_particle)):
                    self.grid_ids[I] = self.grid_ids_buffer[I]
                    self.object_id[I] = self.object_id_buffer[I]
                    self.has_been_surface[I] = self.has_been_surface_buffer[I]
                    self.x_0[I] = self.x_0_buffer[I]
                    self.x[I] = self.x_buffer[I]
                    self.v[I] = self.v_buffer[I]
                    self.v_0[I] = self.v_0_buffer[I]
                    self.acc_v[I] = self.acc_v_buffer[I]
                    self.acc_p[I] = self.acc_p_buffer[I]
                    self.acceleration[I] = self.acceleration_buffer[I]
                    self.m_V[I] = self.m_V_buffer[I]
                    self.m[I] = self.m_buffer[I]
                    self.density[I] = self.density_buffer[I]
                    self.pressure[I] = self.pressure_buffer[I]
                    self.color[I] = self.color_buffer[I]
                    self.color_scalar[I] = self.color_scalar_buffer[I]
                    self.is_dynamic[I] = self.is_dynamic_buffer[I]
                    self.remove_particle[I]=self.remove_particle_buffer[I]
                    self.dPsi[I] = self.dPsi_buffer[I]
                    self.dv[I] = self.dv_buffer[I]
                    self.tem_v[I] = self.tem_v_buffer[I]

                    if(self.solver_sub_type==0):
                        self.dfsph_factor[I] = self.dfsph_factor_buffer[I]
                        self.density_adv[I] = self.density_adv_buffer[I]
                    if(self.flow_map_calculation==2 or self.flow_map_calculation==3):
                        self.traj_index[I] = self.traj_index_buffer[I]
                        self.x_0_traj[I] = self.x_0_traj_buffer[I]
                        self.v_0_traj[I] = self.v_0_traj_buffer[I]
                        self.acc_v_traj[I] = self.acc_v_traj_buffer[I]
                        self.acc_p_traj[I] = self.acc_p_traj_buffer[I]
                        self.dPsi_traj[I] = self.dPsi_traj_buffer[I]


    @ti.kernel
    def prefix_sum_executor_cpu(self,arr:ti.template()):
        ti.loop_config(serialize=True)
        acc=0.0
        for i in arr:
            acc+=arr[i]
            arr[i]=acc


    @ti.kernel
    def domain_boundary_handle_kernel(self):
        for I in ti.grouped(self.x):
            if(self.points_in_domain(self.x[I])):
                pass
    @ti.kernel
    def compute_all_number(self):
        self.particle_actual_num[None]=0
        self.fluid_particle_num[None]=0
        self.air_particle_num[None]=0
        self.solid_particle_num[None]=0
        for I in ti.grouped(self.x):
            if(self.is_dynamic[I]==self.material_fluid):
                self.particle_actual_num[None]+=1
                self.fluid_particle_num[None]+=1
            elif(self.is_dynamic[I]==self.material_air):
                self.particle_actual_num[None]+=1
                self.air_particle_num[None]+=1
            elif(self.is_dynamic[I]==self.material_solid or self.is_dynamic[I]==self.material_static_solid):
                self.particle_actual_num[None]+=1
                self.solid_particle_num[None]+=1


    @ti.kernel
    def compute_actual_number(self):
        self.particle_actual_num[None]=0
        for I in ti.grouped(self.x):
            if(self.is_dynamic[I]!=self.material_unsed):
                self.particle_actual_num[None]+=1

    @ti.kernel
    def compute_air_number(self):
        self.air_particle_num[None]=0
        for I in ti.grouped(self.x):
            if(self.is_dynamic[I]==self.material_air):
                self.air_particle_num[None]+=1
#=====================================================================#
#====================== Uncallable Taichi Function  ==================#
#=====================================================================#
    @ti.func
    def domain_boundary_handle_func(self):
        pass

    @ti.func
    def free_surface_judge_func(self,pos,inner_thick_number,air_thick_number):
        center_cell = self.pos_to_index(pos)
        center_cell_index=self.flatten_grid_index(center_cell)
        # first judge near cell don't have particle
        dont_have_fluid_solid=True
        dont_have_fluid_solid_num=0
        for offset in ti.grouped(ti.ndrange(*((-inner_thick_number, inner_thick_number+1),) * self.dim)):
            if(self.valid_cell(center_cell + offset)):
                grid_index = self.flatten_grid_index(center_cell + offset)
                if(self.grid_particles_fluid_solid_num[grid_index]>0):
                    dont_have_fluid_solid=False
                    dont_have_fluid_solid_num+=1
        # then judge out near cell have particle
        should_have_fluid=False
        should_have_fluid_num=0
        near_points=ti.Vector([0.0 for i in range(self.dim)])
        near_distance=100*self.support_radius
        near_index=-1
        if(dont_have_fluid_solid_num<3):
            for offset in ti.grouped(ti.ndrange(*((-air_thick_number, air_thick_number+1),) * self.dim)):
                not_inner=False
                for k in range(self.dim):
                   if(abs(offset[k])>inner_thick_number):
                       not_inner=True
                if(not_inner):
                    if(self.valid_cell(center_cell + offset)):
                        grid_index = self.flatten_grid_index(center_cell + offset)
                        if(self.grid_particles_num[grid_index]>0):
                            for I in range(self.grid_particles_num_all[ti.max(0, grid_index-1)], self.grid_particles_num_all[grid_index]):
                                if((self.x[I]-pos).norm()<near_distance and self.is_dynamic[I]==self.material_fluid):
                                    near_distance=(self.x[I]-pos).norm()
                                    near_points=self.x[I]
                                    near_index=I
                            should_have_fluid=True
                            should_have_fluid_num+=1
        return should_have_fluid and dont_have_fluid_solid,near_points,near_index

    @ti.func
    def air_near_find_func(self,pos,air_thick_number):
        center_cell = self.pos_to_index(pos)
        center_cell_index=self.flatten_grid_index(center_cell)
        near_distance=100*self.support_radius
        near_index=-1
        for offset in ti.grouped(ti.ndrange(*((-air_thick_number, air_thick_number+1),) * self.dim)):
            if(self.valid_cell(center_cell + offset)):
                grid_index = self.flatten_grid_index(center_cell + offset)
                if(self.grid_particles_num[grid_index]>0):
                    for I in range(self.grid_particles_num_all[ti.max(0, grid_index-1)], self.grid_particles_num_all[grid_index]):
                        if((self.x[I]-pos).norm()<near_distance and self.is_dynamic[I]==self.material_fluid):
                            near_distance=(self.x[I]-pos).norm()
                            near_index=I
        return near_index


    @ti.func
    def air_remove_judge_func(self,pos,inner_thick_number):
        center_cell = self.pos_to_index(pos)
        center_cell_index=self.flatten_grid_index(center_cell)
        # first judge near cell don't have particle
        dont_have_fluid_solid=True
        dont_have_fluid_solid_num=0
        for offset in ti.grouped(ti.ndrange(*((-inner_thick_number, inner_thick_number+1),) * self.dim)):
            if(self.valid_cell(center_cell + offset)):
                grid_index = self.flatten_grid_index(center_cell + offset)
                if(self.grid_particles_fluid_solid_num[grid_index]>0):
                    dont_have_fluid_solid=False
                    dont_have_fluid_solid_num+=1

        return not dont_have_fluid_solid

    @ti.func
    def valid_cell(self,cell):
        valid=True
        for i in range(self.dim):
            if(cell[i]<0 or cell[i]>=self.grid_num_vec[None][i]):
                valid=False
        return valid
