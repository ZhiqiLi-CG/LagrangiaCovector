import taichi as ti
import numpy as np

@ti.data_oriented
class Basic:
    def __init__(self, particle_system):
        self.ps = particle_system
        self.check=ti.field(int,shape=(1,))
        self.check_assign=ti.field(int,shape=(1,))

    @ti.kernel
    def copy_to_numpy(self, np_arr: ti.types.ndarray(), src_arr: ti.template()):
        for i in range(self.particle_num[None]):
            np_arr[i] = src_arr[i]

    @ti.kernel
    def set_pattern(self,src:ti.template(),dist:ti.template(),pattern:int):
        for I in ti.grouped(src):
            if(pattern==0):
                dist[I][0]=src[I][0]
                dist[I][1]=src[I][1]
            elif(pattern==1):
                dist[I][0]=src[I][1]
                dist[I][1]=src[I][0]
            elif(pattern==2):
                dist[I][0]=src[I][0]
                dist[I][1]=-src[I][1]
            elif(pattern==3):
                dist[I][0]=src[I][1]
                dist[I][1]=-src[I][0]

    @ti.kernel
    def assign_mat2traj(self, source:ti.template(),dist:ti.template()):
        for I in ti.grouped(source):
            idx=self.ps.traj_index[I]
            for j in range(self.ps.dim):
                for k in range(self.ps.dim):
                    dist[I][j,idx*self.ps.dim+k]=source[I][j,k]

    @ti.func
    def eye_matrix(self):
        mat=ti.Matrix([[0.0 for i in range(self.ps.dim)] for j in range(self.ps.dim)])
        for i in range(self.ps.dim):
            mat[i,i]=1
        return mat

    @ti.func
    def zero_matrix(self):
        mat=ti.Matrix([[0.0 for i in range(self.ps.dim)] for j in range(self.ps.dim)])
        return mat

    @ti.func
    def zero_vector(self):
        vec=ti.Vector([0.0 for i in range(self.ps.dim)])
        return vec

    @ti.kernel
    def assign_vec2traj(self, source:ti.template(),dist:ti.template()):
        for I in ti.grouped(source):
            idx=self.ps.traj_index[I]
            for k in range(self.ps.dim):
                dist[I][idx*self.ps.dim+k]=source[I][k]

    @ti.kernel
    def assign_scalar2traj(self, source:ti.template(),dist:ti.template()):
        for I in ti.grouped(source):
            idx=self.ps.traj_index[I]
            dist[I][idx]=source[I]

    @ti.func
    def assign_traj2mat(self, I, idx, source):
        res=ti.Matrix([[0.0 for _ in range(self.ps.dim)] for _ in range(self.ps.dim)] )
        for j in range(self.ps.dim):
            for k in range(self.ps.dim):
                res[j,k]=source[I][j,idx*self.ps.dim+k]
        return res

    @ti.func
    def assign_traj2vec(self, I, idx, source):
        res=ti.Vector([0.0 for i in range(self.ps.dim)] )
        for k in range(self.ps.dim):
            res[k]=source[I][idx*self.ps.dim+k]
        return res

    @ti.func
    def assign_traj2scalar(self, I, idx, source):
        return source[I][idx]

    @ti.kernel
    def assign(self, source:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(source):
            if(only_element==0 or \
               (only_element==1 and self.ps.is_dynamic[I]==self.ps.material_fluid) or\
               (only_element==2 and self.ps.is_dynamic[I]!=self.ps.material_unsed) or\
               (only_element==3 and self.ps.is_dynamic[I]==self.ps.material_fluid and self.ps.boundary_point_detect[I]==0)
               ):
                dist[I]=source[I]
    @ti.kernel
    def assign2(self, source:ti.template(),dist:ti.template(),only_element:int):
        for I in ti.grouped(source):
            if(only_element==4 and (self.ps.is_dynamic[I]==self.ps.material_fluid or self.ps.is_dynamic[I]==self.ps.material_air)):
                if((source[I]-dist[I]).norm()<self.ps.support_radius):
                    dist[I]=source[I]
    @ti.kernel
    def compare_scalar(self, data1:ti.template(),data2:ti.template()):
        for I in ti.grouped(data1):
            if(abs(data1[I]-data2[I])>1e-10):
                print("diff",data1[I],data2[I],I,self.ps.x[I])

    @ti.kernel
    def copy(self, data1:ti.template(),data2:ti.template()):
        for I in ti.grouped(data1):
            data1[I]=data2[I]

    @ti.kernel
    def compare_vector(self, data1:ti.template(),data2:ti.template()):
        for I in ti.grouped(data1):
            if((data1[I]-data2[I]).norm()>1e-10):
                print("diff",data1[I],data2[I],I,self.ps.x[I])

    @ti.kernel
    def print_field(self,field:ti.template()):
        for i in field:
            if(self.ps.is_dynamic[i]==1):
                print("test:",i,field[i]*100000,self.ps.x[i],self.ps.is_dynamic[i])
