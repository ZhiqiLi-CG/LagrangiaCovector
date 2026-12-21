import taichi as ti
import numpy as np
from solver.math_solver.diff_operator import Diff_Operator


@ti.data_oriented
class Flow_Map_Calculation(Diff_Operator):
    def __init__(self, particle_system,density_0,dt):
        Diff_Operator.__init__(self,particle_system,density_0)
        self.max_det=2
        self.g = ti.Vector(np.array(self.ps.cfg.get_cfg("gravitation")))

    def calculate_curl(self,method):
        self.calculate_vector_gradient(method,self.ps.v,self.ps.dv,False,5)
        if(self.ps.dim==2):
            self.calculate_curl_kernel_2D()
        elif(self.ps.dim==3):
            self.calculate_curl_kernel_3D()

    @ti.kernel
    def calculate_curl_kernel_2D(self):
        for I in ti.grouped(self.ps.dv):
            self.ps.curl[I]=self.ps.dv[I][0,1]-self.ps.dv[I][1,0]

    @ti.kernel
    def calculate_curl_kernel_3D(self):
        for I in ti.grouped(self.ps.dv):
            self.ps.curl_vector[I]=ti.Vector([
                    self.ps.dv[I][2,1]-self.ps.dv[I][1,2],
                    self.ps.dv[I][0,2]-self.ps.dv[I][2,0],
                    self.ps.dv[I][1,0]-self.ps.dv[I][0,1]
                    ]
            )
            self.ps.curl[I]=self.ps.curl_vector[I].norm()
            self.ps.v_scalar[I]=self.ps.v[I].norm()

    def test_flowmap_accuracy(self,method):
        self.calculate_vector_gradient(method,self.ps.x,self.ps.dPsi_self,False,3)
        self.calculate_vector_divergence(method,self.ps.x,self.ps.dPsi_div_self,False)
        if(self.ps.dim==2):
            self.set_pattern(self.ps.x,self.ps.x2,1)
            self.calculate_vector_divergence(method,self.ps.x2,self.ps.dPsi_div_self2,False)
            self.set_pattern(self.ps.x,self.ps.x3,2)
            self.calculate_vector_divergence(method,self.ps.x3,self.ps.dPsi_div_self3,False)
            self.set_pattern(self.ps.x,self.ps.x4,3)
            self.calculate_vector_divergence(method,self.ps.x4,self.ps.dPsi_div_self4,False)
            self.calculate_vector_gradient(method,self.ps.v,self.ps.dv,False,5)

    def store_flowmap_info(self):
        only_element=0
        self.add_constant(self.ps.traj_index,1,self.ps.traj_index,only_element)
        self.mod_constant(self.ps.traj_index,self.ps.traj_length,self.ps.traj_index,only_element)
        self.assign_vec2traj(self.ps.x_0,self.ps.x_0_traj)
        self.assign_vec2traj(self.ps.v_0,self.ps.v_0_traj)
        self.assign_vec2traj(self.ps.acc_v,self.ps.acc_v_traj)
        self.assign_scalar2traj(self.ps.acc_p,self.ps.acc_p_traj)
        self.assign_mat2traj(self.ps.dPsi,self.ps.dPsi_traj)

    @ti.kernel
    def backtrace_flowmap(self,traj_now_length:int):
        for I in ti.grouped(self.ps.x):
            if(self.ps.is_dynamic[I]==self.ps.material_fluid):
                self.ps.traj_back_index[I]=0
                for i in range(self.ps.traj_length-1):
                    if(i>=traj_now_length):
                        break
                    idx=(self.ps.traj_index[I]-i+self.ps.traj_length)%self.ps.traj_length
                    judge=abs(ti.math.determinant(self.ps.dPsi_use[I]@self.assign_traj2mat(I,idx,self.ps.dPsi_traj)))
                    if(judge>1+self.max_det or judge<1-self.max_det):
                            print("too large or too small det",abs(ti.math.determinant(self.ps.dPsi_use[I]@self.assign_traj2mat(I,idx,self.ps.dPsi_traj))))
                            break
                    self.ps.traj_back_index[I]+=1
                    self.ps.dPsi_use[I]=self.assign_traj2mat(I,idx,self.ps.dPsi_traj)@self.ps.dPsi_use[I]
                    self.ps.x_0_use[I]=self.assign_traj2vec(I,idx,self.ps.x_0_traj)
                    self.ps.v_0_use[I]=self.assign_traj2vec(I,idx,self.ps.v_0_traj)
                    self.ps.acc_v_use[I]+=self.assign_traj2vec(I,idx,self.ps.acc_v_traj)
                    self.ps.acc_p_use[I]+=self.assign_traj2scalar(I,idx,self.ps.acc_p_traj)

    @ti.kernel
    def activate_value_to_use(self):
        for I in ti.grouped(self.ps.x):
            self.ps.dPsi_use[I]=self.ps.dPsi[I]
            self.ps.x_0_use[I]=self.ps.x_0[I]
            self.ps.v_0_use[I]=self.ps.v_0[I]
            self.ps.acc_v_use[I]=self.ps.acc_v[I]
            self.ps.acc_p_use[I]=self.ps.acc_p[I]

    def update_dPsi(self,flow_map_calculation,method,dt):
        # flow-map accuracy check (debug mode)
        if(self.ps.debug==1):
            self.test_flowmap_accuracy(method)
        self.ps.traj_back_index.fill(0)
        print("use flow map calculation method:",flow_map_calculation)
        if(flow_map_calculation==0):
            self.compute_dPsi(method,dt)
            self.activate_value_to_use()
        elif(flow_map_calculation==1):
            self.advect_dPsi(method,dt)
            self.activate_value_to_use()
        elif(flow_map_calculation==2):
            self.compute_dPsi(method,dt)
            self.activate_value_to_use()
            self.backtrace_flowmap(self.ps.traj_now_length)
        elif(flow_map_calculation==3):
            self.advect_dPsi(method,dt)
            self.activate_value_to_use()
            self.backtrace_flowmap(self.ps.traj_now_length)

        else:
            raise NotImplementedError
    def reset_dPsi(self,flow_map_calculation,method,dt,is_init=0):
        # flow_map_calculation 2 and 3 are not supported
        if(flow_map_calculation==2 or flow_map_calculation==3):
            if(is_init==0):
                if(flow_map_calculation==2):
                    # calculate the dPsi of last time
                    print("calculate the dPsi of last time")
                    self.compute_dPsi(method,dt)
                self.ps.traj_now_length+=1
                print("self.ps.traj_now_length ",self.ps.traj_now_length)
                self.store_flowmap_info()
            else:
                self.ps.traj_index.fill(-1)
        self.reset_dPsi_kernel()

    @ti.kernel
    def reset_dPsi_kernel(self):
        for p_i in ti.grouped(self.ps.x_0):
            self.ps.dPsi[p_i]=self.eye_matrix()
            self.ps.x_0[p_i]=self.ps.x[p_i]
            self.ps.v_0[p_i]=self.ps.v[p_i]
            self.ps.acc_v[p_i]=self.zero_vector()
            self.ps.acc_p[p_i]=0
            self.ps.has_been_surface[p_i]=0

    def advect_dPsi(self,method,dt):
        print("Method for advection",method)
        self._advect_Psi_kernel(dt)
    def compute_dPsi(self,method,dt):
        print("Method for advection",method)
        self.calculate_vector_gradient(method,self.ps.x_0,self.ps.dPsi,False,3)

################################################
# Callable
################################################
    @ti.func
    def fxy(self,y,p_i):
        return -y@self.ps.dv[p_i]

    @ti.kernel
    def _advect_Psi_kernel_RK4(self,dt:ti.template()):
        print("compare:",self.dt[None],dt[None])
        for p_i in ti.grouped(self.ps.x_0):
            if self.ps.is_dynamic[p_i] == self.ps.material_fluid:
                k1=self.fxy(self.ps.dPsi[p_i],p_i)
                k2=self.fxy(k1*dt[None]*0.5+self.ps.dPsi[p_i],p_i)
                k3=self.fxy(k2*dt[None]*0.5+self.ps.dPsi[p_i],p_i)
                k4=self.fxy(k3*dt[None]+self.ps.dPsi[p_i],p_i)
                self.ps.dPsi[p_i]+=dt[None]/6*(k1+2*k2+2*k3+k4)


    @ti.kernel
    def _advect_Psi_kernel(self,dt:ti.template()):
        for p_i in ti.grouped(self.ps.x_0):
            if self.ps.is_dynamic[p_i] == self.ps.material_fluid:
                tem=self.ps.dPsi[p_i]
                self.ps.dPsi[p_i]+=-self.ps.dPsi[p_i]@self.ps.dv[p_i]*dt[None]

    @ti.kernel
    def covector_advect(self,dt:ti.template(),thick:int):
        # Update position
        for p_i in ti.grouped(self.ps.v):
            if self.ps.is_dynamic[p_i] == self.ps.material_fluid:
                self.ps.long_v[p_i]= self.ps.acc_v_use[p_i]+self.ps.dPsi_use[p_i].transpose() @ self.ps.v_0_use[p_i]

#==============================================================
#=====================free surface spectial treat==============
#===============================================================

    def near_free_surface_fluid_marker(self,thick=3):
        self.init_marker(thick)
        for i in range(thick):
            self.assign(self.ps.is_dynamic_surface_marker,self.ps.is_dynamic_surface_marker_tem,0)
            self.assign(self.ps.is_dynamic_solid_marker,self.ps.is_dynamic_solid_marker_tem,0)
            self.marker_progress(self.ps.edge_number[None])
            self.assign(self.ps.is_dynamic_surface_marker_tem,self.ps.is_dynamic_surface_marker,0)
            self.assign(self.ps.is_dynamic_solid_marker_tem,self.ps.is_dynamic_solid_marker,0)
        self.update_free_surface_history_info(thick)

    @ti.kernel
    def update_free_surface_history_info(self,thick:int):
        for I in ti.grouped(self.ps.x):
            if(self.ps.is_dynamic_surface_marker[I]<thick or self.ps.is_dynamic_solid_marker[I]<thick):
                self.ps.has_been_surface[I]=1


    @ti.kernel
    def init_marker(self,thick:int):
        self.ps.is_dynamic_surface_marker.fill(thick)
        self.ps.is_dynamic_solid_marker.fill(thick)
        for I in ti.grouped(self.ps.x):
            if(self.ps.is_dynamic[I]==self.ps.material_air):
                self.ps.is_dynamic_surface_marker[I]=-1
            if(self.ps.is_solid(I)):
                self.ps.is_dynamic_solid_marker[I]=-1

    @ti.kernel
    def marker_progress(self,edge_number:int):
        for I in ti.grouped(self.ps.vor_edge_position):
            if(I[0]<edge_number):
                p1,p2=self.ps.vor_edge_position[I][0],self.ps.vor_edge_position[I][1]
                if(p1!=0 or p2!=0):
                    if(self.ps.is_dynamic[p1]==self.ps.material_fluid):
                        ti.atomic_min(self.ps.is_dynamic_surface_marker_tem[p1], self.ps.is_dynamic_surface_marker[p2]+1)
                    if(self.ps.is_dynamic[p2]==self.ps.material_fluid):
                        ti.atomic_min(self.ps.is_dynamic_surface_marker_tem[p2], self.ps.is_dynamic_surface_marker[p1]+1)

                    if(self.ps.is_dynamic[p1]==self.ps.material_fluid):
                        ti.atomic_min(self.ps.is_dynamic_solid_marker_tem[p1], self.ps.is_dynamic_solid_marker[p2]+1)
                    if(self.ps.is_dynamic[p2]==self.ps.material_fluid):
                        ti.atomic_min(self.ps.is_dynamic_solid_marker_tem[p2], self.ps.is_dynamic_solid_marker[p1]+1)
