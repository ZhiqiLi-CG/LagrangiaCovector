import taichi as ti
import numpy as np
from scipy.spatial import Voronoi
from scipy.spatial import KDTree

from solver.math_solver.different_diff_scheme.diff_base import Diff_Base
import time
@ti.data_oriented
class Voronoi_Diff_Base(Diff_Base):
    def __init__(self, particle_system,density_0):
        Diff_Base.__init__(self,particle_system,density_0)
#########################################################
### Pre computation
#########################################################
    @ti.kernel
    def test_point(self)->bool:
        broken=False
        print(">>>>>>>begin to test!")
        for I in ti.grouped(self.ps.x):
            if(self.ps.is_dynamic[I]==4 and I[0]<self.ps.particle_actual_num[None]):
                print(">>>>>>>",I)
                broken=True
            if(self.ps.remove_particle[I]==self.ps.is_remove_particle):
                print("bad remove, >>>>>>>",I)
                broken=True
        return broken


    def _Voronoi_calculate_info(self):
        print("For voronoi calculation, we only consider the actual points:",self.ps.particle_actual_num[None])
        broken=self.test_point()
        if(broken):
            print("particle system is broken, please check")
            raise RuntimeError
        T1 = time.time()
        points_np= self.ps.x.to_numpy()
        self.vor = Voronoi(points_np[0:self.ps.particle_actual_num[None],:])
        T2 = time.time()
        print("total_time for voronoi generating:",(T2-T1)*1000,"ms")
        T3 = time.time()
        vor_vertices_np=self.vor.vertices.astype(np.float32)
        vor_points_np=self.vor.points.astype(np.float32)
        vor_edge_position_np=np.array(self.vor.ridge_points)
        if(self.ps.dim==2):
            vor_edge_vertice_np=np.array(self.vor.ridge_vertices)
        elif(self.ps.dim==3):
            vor_edge_vertice_np=np.zeros(shape=(len(self.vor.ridge_vertices),self.ps.max_edge_vertices_number),dtype=int)
            vor_edge_vertice_number_np=np.zeros(shape=(len(self.vor.ridge_vertices),),dtype=int)
            T4 = time.time()
            print("total_time for prepare array:",(T4-T3)*1000,"ms")
            T5 = time.time()
            a=self.vor.ridge_vertices
            for i in range(len(a)):
                edge_number=len(a[i])
                vor_edge_vertice_np[i,0:edge_number]=np.array(a[i])
                vor_edge_vertice_number_np[i]=edge_number
            T6 = time.time()
            print("total_time for transfering to np array:",(T6-T5)*1000,"ms")
        T7 = time.time()
        self.ps.vor_vertices.fill(0.0)
        self.ps.vor_points.fill(0.0)
        self.ps.vor_edge_vertice.fill(0)
        if(self.ps.dim==3):
            self.ps.vor_edge_vertice_number.fill(0)
        self.ps.vor_edge_position.fill(0)
        self.ps.vor_regions_volume.fill(0)
        self.ps.vor_edge_area.fill(0)
        self.ps.vor_edge_center.fill(0)
        self.ps.vor_bad_cell.fill(0)
        T8 = time.time()
        print("total_time for filling zero:",(T8-T7)*1000,"ms")
        print("vor_edge_vertice_np.shape[0]",vor_edge_vertice_np.shape[0])
        self.ps.edge_number[None]=vor_edge_vertice_np.shape[0]


        self._Voronoi_set_func(vor_vertices_np,self.ps.vor_vertices,float)
        self._Voronoi_set_func(vor_points_np,self.ps.vor_points,float)
        if(self.ps.dim==3):
            self._Voronoi_set_func(vor_edge_vertice_number_np,self.ps.vor_edge_vertice_number,int)
            self._Voronoi_set_func(vor_edge_vertice_np,self.ps.vor_edge_vertice,int)
        elif(self.ps.dim==2):
            self._Voronoi_set_func(vor_edge_vertice_np,self.ps.vor_edge_vertice,int)
        self._Voronoi_set_func(vor_edge_position_np,self.ps.vor_edge_position,int)
        print("finish transfer to GPU")
        T8 = time.time()
        print(f"#### CPU Voronoi calculation time: {(T8-T1)*1000} ms")

        self.Voronoi_edge_center_calculate()
        self.Voronoi_edge_area_calculate()
        self.Voronoi_volume_calculate(self.ps.edge_number[None])
        self.Voronoi_center_calculate()
        self._check_volume()
        print("finish calculate the voronoi info data")
        T8 = time.time()
        print(f"#### Total Voronoi calculation time (including calculations on the GPU): {(T8 - T1)*1000} ms")


    def Voronoi_edge_center_calculate(self):
        if(self.ps.dim==2):
            self._Voronoi_edge_center_calculate_2D_kernel(self.ps.edge_number[None])
        elif(self.ps.dim==3):
            self._Voronoi_edge_center_calculate_3D_kernel(self.ps.edge_number[None])
        else:
            raise NotImplementedError

    def Voronoi_edge_center_refine_calculate(self):
        self._Voronoi_edge_center_refine_calculate_kernel(self.ps.edge_number[None])

    def Voronoi_edge_area_calculate(self):
        if(self.ps.dim==2):
            self._Voronoi_edge_area_calculate_2D_kernel(self.ps.edge_number[None])
        elif(self.ps.dim==3):
            self._Voronoi_edge_area_calculate_3D_kernel(self.ps.edge_number[None])
        else:
            raise NotImplementedError

    def Voronoi_volume_calculate(
        self,
        edge_number:int
    ):
        if(self.ps.dim==2):
            self.Voronoi_volume_calculate_2D(edge_number)
        elif(self.ps.dim==3):
            self.Voronoi_volume_calculate_3D(edge_number)


    def Voronoi_center_sum_calculate(
        self,
        edge_number:int
    ):
        if(self.ps.dim==2):
            self.Voronoi_center_sum_calculate_2D(edge_number)
        elif(self.ps.dim==3):
            self.Voronoi_center_sum_calculate_3D(edge_number)

    def Voronoi_center_calculate(
        self
    ):
        self.ps.vor_center.fill(0.0)
        self.Voronoi_center_sum_calculate(self.ps.edge_number[None])
        self.divide(self.ps.vor_center,self.ps.vor_regions_volume,self.ps.vor_center,2)
        self.test_center()

    def Voronoi_center_calculate_old(
        self
    ):
        self.ps.vor_center.fill(0.0)
        self.ps.vor_regions_vertices_number.fill(0)
        self.Voronoi_center_sum_calculate_old(self.ps.edge_number[None])
        self.divide(self.ps.vor_center,self.ps.vor_regions_vertices_number,self.ps.vor_center,2)

    @ti.kernel
    def test_center(
        self,
    ):
        for I in ti.grouped(self.ps.x):
            self.ps.diff_x[I]=self.ps.vor_center[I]-self.ps.x[I]

    @ti.kernel
    def Set_Fluid_Air_Boundary(
        self,
        edge_number:int,
        src:ti.template()
    ):
        for edge_index in ti.grouped(self.ps.vor_edge_position):
            if(edge_index[0]<edge_number):
                p1,p2=self.ps.vor_edge_position[edge_index][0],self.ps.vor_edge_position[edge_index][1]
                if((p1!=0 or p2!=0)):
                    p_air_fluid,q_air_fluid=self.ps.air_fluid_interface(p1,p2)
                    if(p_air_fluid!=-1 and q_air_fluid!=-1):
                        pass

    @ti.kernel
    def Set_Fluid_Solid_Boundary(
        self,
        edge_number:int,
        result:ti.template()
    ):
        result.fill(0)
        for edge_index in ti.grouped(self.ps.vor_edge_position):
            if(edge_index[0]<edge_number):
                p1,p2=self.ps.vor_edge_position[edge_index][0],self.ps.vor_edge_position[edge_index][1]
                if((p1!=0 or p2!=0)):
                    p_solid_fluid,q_solid_fluid=self.ps.solid_fluid_interface(p1,p2)
                    if(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        dist=self.ps.vor_points[p_solid_fluid]-self.ps.vor_points[q_solid_fluid]
                        self.ps.v[q_solid_fluid]=self.ps.v[p_solid_fluid]
                        if(dist.norm()>0):
                            dist=dist/dist.norm()

    @ti.kernel
    def Print_Fluid_Solid_Boundary(
        self,
        edge_number:int,
        result:ti.template()
    ):
        result.fill(0)
        for edge_index in ti.grouped(self.ps.vor_edge_position):
            if(edge_index[0]<edge_number):
                p1,p2=self.ps.vor_edge_position[edge_index][0],self.ps.vor_edge_position[edge_index][1]
                if((p1!=0 or p2!=0)):
                    p_solid_fluid,q_solid_fluid=self.ps.solid_fluid_interface(p1,p2)
                    if(p_solid_fluid!=-1 and q_solid_fluid!=-1):
                        dist=self.ps.vor_points[p_solid_fluid]-self.ps.vor_points[q_solid_fluid]
                        if(dist.norm()>0):
                            dist=dist/dist.norm()
                            pre=result[q_solid_fluid]
                            result[q_solid_fluid]+=(dist*dist.dot(self.ps.v[q_solid_fluid]-self.ps.v[p_solid_fluid]))
                            print("after minus",q_solid_fluid,pre,result[q_solid_fluid],self.ps.v[q_solid_fluid],self.ps.v[p_solid_fluid],dist*dist.dot(self.ps.v[q_solid_fluid]-self.ps.v[p_solid_fluid]))

#############################################################
### precondition set
#############################################################
    @ti.kernel
    def set_jaccobi_preconditioener(self):
        for I in self.ps.x:
            if(self.ps.is_dynamic[I]==self.ps.material_fluid):
                val=(
                    1/self.ps.vor_regions_volume[I]*(self.ps.CG_Jaccobi_pre1[I].dot(self.ps.CG_Jaccobi_pre3[I]))+self.ps.CG_Jaccobi_pre2[I]
                )
                if(val>1e-10):
                    self.ps.CG_Jaccobi_pre[I]=1/val
                else:
                    self.ps.CG_Jaccobi_pre[I]=0

    @ti.kernel
    def ignore_boundary_pre_conditioner(
        self
    ):
        for I in self.ps.x:
            if(self.ps.is_dynamic[I]==self.ps.material_fluid):
                if(self.ps.boundary_set_manual_map(self.ps.x[I])==1):
                    self.ps.CG_Jaccobi_pre[I]=0
                else:
                    self.ps.CG_Jaccobi_pre[I]=1000
#############################################################
### Not Callable
#############################################################
    def _Voronoi_set_func(self,arr_raw,field,dtype):
        arr=np.copy(arr_raw)
        if(hasattr(field,'n')):
            arr.resize((field.shape[0],field.n))
        else:
            arr.resize(field.shape[0])
        field.from_numpy(arr)


    @ti.kernel
    def _set_field_kernel(self,src:ti.template(),dist:ti.template()):
        for i in src:
            dist[i]=src[i]

    @ti.kernel
    def _check_volume(
        self
    ):
        for I in ti.grouped(self.ps.vor_regions_volume):
            if(self.ps.vor_regions_volume[I]==0):
                self.ps.vor_regions_volume[I]=1e-10

    @ti.kernel
    def _Voronoi_set_boundary_vector_divergence_zero(self,result_data:ti.template()):
        for i in result_data:
            if(not self.ps.is_dynamic[i]):
                result_data[i]=ti.Vector([0.0 for i in range(self.ps.dim)])


####################################################
####    uncallable: caluclate edge center
####################################################
    @ti.kernel
    def  _Voronoi_edge_center_refine_calculate_kernel(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_edge_center_calculate_refine(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.x,
                self.ps.vor_edge_center
            )

    @ti.kernel
    def _Voronoi_edge_center_calculate_2D_kernel(
        self,
        edge_number:int
    ):
        print("self.edge_number",edge_number)
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_edge_center_calculate_2D(
                I,
                edge_number,
                self.ps.vor_edge_vertice,
                self.ps.vor_vertices,
                self.ps.vor_edge_center
            )

    @ti.func
    def _Voronoi_edge_center_calculate_refine(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_center:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            edge_center[edge_index]=(points[p1]+points[p2])/2

    @ti.func
    def _Voronoi_edge_center_calculate_2D(
        self,
        edge_index:int,
        edge_number:int,
        edge_vertice:ti.template(),
        vertices:ti.template(),
        edge_center:ti.template()
    ):

        if(edge_index[0]<edge_number):
            v1,v2=edge_vertice[edge_index][0],edge_vertice[edge_index][1]
            if(v1!=-1 and v2!=-1):
                edge_center[edge_index]=(vertices[v1]+vertices[v2])/2

    @ti.kernel
    def _Voronoi_edge_center_calculate_3D_kernel(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_edge_center_calculate_3D(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.x,
                self.ps.vor_edge_vertice,
                self.ps.vor_edge_vertice_number,
                self.ps.vor_vertices,
                self.ps.vor_edge_center
            )

    @ti.func
    def _Voronoi_edge_center_calculate_3D(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_vertice:ti.template(),
        edge_vertice_number:ti.template(),
        vertices:ti.template(),
        edge_center:ti.template()
    ):
        if(edge_index[0]<edge_number):
            # first find tem_center
            edge_center_tem=ti.Vector([0.0 for i in range(self.ps.dim)])
            vertice_number=edge_vertice_number[edge_index]
            num=0
            for i in range(vertice_number):
                v=edge_vertice[edge_index][i]
                if(v!=-1):
                    num+=1
                    edge_center_tem+=vertices[v]
                else:
                    p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
                    self.ps.vor_bad_cell[p1]=1
                    self.ps.vor_bad_cell[p2]=1

            edge_center_tem=edge_center_tem/num
            # then calculate the real center
            first_v,last_v=-1,-1
            edge_area=0.0
            for i in range(vertice_number):
                v=edge_vertice[edge_index][i]
                if(last_v!=-1 and v!=-1):
                    one_area=0.5*ti.math.cross(vertices[v]-edge_center_tem,vertices[last_v]-edge_center_tem).norm()
                    edge_area+=one_area
                    edge_center[edge_index]+=1.0/3*(vertices[v]+vertices[last_v]+edge_center_tem)*one_area
                if(v!=-1):
                    last_v=v
                    if(first_v==-1):
                        first_v=v
            if(last_v!=-1 and first_v!=-1):
                one_area=0.5*ti.math.cross(vertices[last_v]-edge_center_tem,vertices[first_v]-edge_center_tem).norm()
                edge_area+=one_area
                edge_center[edge_index]+=1.0/3*(vertices[first_v]+vertices[last_v]+edge_center_tem)*one_area

            if(edge_area>1e-10):
                edge_center[edge_index]=edge_center[edge_index]/ edge_area
            else:
                edge_center[edge_index]=edge_center_tem

####################################################
####    uncallable: caluclate edge area
####################################################
    @ti.kernel
    def _Voronoi_edge_area_calculate_2D_kernel(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_edge_area_calculate_2D(
                I,
                edge_number,
                self.ps.vor_edge_vertice,
                self.ps.vor_vertices,
                self.ps.vor_edge_area,
                self.ps.vor_edge_norm
            )

    @ti.func
    def _Voronoi_edge_area_calculate_2D(
        self,
        edge_index:int,
        edge_number:int,
        edge_vertice:ti.template(),
        vertices:ti.template(),
        edge_area:ti.template(),
        edge_norm:ti.template()
    ):
        if(edge_index[0]<edge_number):
            v1,v2=edge_vertice[edge_index][0],edge_vertice[edge_index][1]
            if(v1!=-1 and v2!=-1):
                edge_area[edge_index]=(vertices[v1]-vertices[v2]).norm()
                edge_norm[edge_index]=(vertices[v1]-vertices[v2])
            else:
                edge_area[edge_index]=0
                edge_norm[edge_index]=ti.Vector([0.0 for i in range(self.ps.dim)])

    @ti.kernel
    def _Voronoi_edge_area_calculate_3D_kernel(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_edge_area_calculate_3D(
                I,
                edge_number,
                self.ps.vor_edge_vertice,
                self.ps.vor_edge_vertice_number,
                self.ps.vor_edge_center,
                self.ps.vor_edge_position,
                self.ps.vor_vertices,
                self.ps.vor_edge_area,
                self.ps.vor_edge_norm
            )

    @ti.func
    def _Voronoi_edge_area_calculate_3D(
        self,
        edge_index:int,
        edge_number:int,
        edge_vertice:ti.template(),
        edge_vertice_number:ti.template(),
        edge_center:ti.template(),
        edge_point:ti.template(),
        vertices:ti.template(),
        edge_area:ti.template(),
        edge_norm:ti.template()
    ):
        if(edge_index[0]<edge_number):
            vertice_number=edge_vertice_number[edge_index]
            last_v,first_v=-1,-1
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            dist=self.ps.x[p1]-self.ps.x[p2]
            for i in range(vertice_number):
                v=edge_vertice[edge_index][i]
                if(last_v!=-1 and v!=-1):
                    edge_area[edge_index]+=0.5*ti.math.cross(vertices[v]-edge_center[edge_index],vertices[last_v]-edge_center[edge_index]).dot(dist)
                if(v!=-1):
                    last_v=v
                    if(first_v==-1):
                        first_v=v

            if(last_v!=-1 and first_v!=-1):
                edge_area[edge_index]+=0.5*ti.math.cross(vertices[first_v]-edge_center[edge_index],vertices[last_v]-edge_center[edge_index]).dot(dist)
            edge_area[edge_index]=abs(edge_area[edge_index])/dist.norm()

            edge_norm[edge_index]=self.ps.x[p1]-self.ps.x[p2]
            edge_norm[edge_index]=edge_norm[edge_index]/edge_norm[edge_index].norm()

####################################################
####    uncallable: caluclate volume
####################################################
    @ti.kernel
    def Voronoi_volume_calculate_2D(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_volume_calculate_based_edge_2D(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_area,
                self.ps.vor_edge_center,
                self.ps.vor_edge_norm,
                self.ps.vor_regions_volume
            )

    @ti.kernel
    def Voronoi_volume_calculate_3D(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_volume_calculate_based_edge_3D(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_area,
                self.ps.vor_edge_center,
                self.ps.vor_edge_norm,
                self.ps.vor_regions_volume
            )
    @ti.func
    def _Voronoi_volume_calculate_based_edge_2D(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_area:ti.template(),
        edge_center:ti.template(),
        edge_norm:ti.template(),
        region_volume:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if(p1!=-1 and p2!=-1):
                region_volume[p1]+=0.5*abs(ti.math.cross(edge_center[edge_index]-points[p1],edge_norm[edge_index]))
                region_volume[p2]+=0.5*abs(ti.math.cross(edge_center[edge_index]-points[p2],edge_norm[edge_index]))

    @ti.func
    def _Voronoi_volume_calculate_based_edge_3D(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_area:ti.template(),
        edge_center:ti.template(),
        edge_norm:ti.template(),
        region_volume:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if(p1!=-1 and p2!=-1):
                dist=self.ps.x[p1]-self.ps.x[p2]
                if(dist.norm()>1e-10):
                    dist=dist/dist.norm()
                    region_volume[p1]+=1.0/3*ti.math.dot(points[p1]-edge_center[edge_index],dist) *edge_area[edge_index]
                    region_volume[p2]+=1.0/3*ti.math.dot(edge_center[edge_index]-points[p2],dist)*edge_area[edge_index]
####################################################
####    uncallable: caluclate cell center
####################################################
    @ti.kernel
    def Voronoi_center_sum_calculate_2D(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_center_calculate_based_edge_2D(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_area,
                self.ps.vor_edge_center,
                self.ps.vor_edge_norm,
                self.ps.vor_center
                )

    @ti.kernel
    def Voronoi_center_sum_calculate_3D(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_center_calculate_based_edge_3D(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_points,
                self.ps.vor_edge_area,
                self.ps.vor_edge_center,
                self.ps.vor_edge_norm,
                self.ps.vor_center
                )

    @ti.kernel
    def Voronoi_center_sum_calculate_old(
        self,
        edge_number:int
    ):
        for I in ti.grouped(self.ps.vor_edge_vertice):
            self._Voronoi_center_calculate_based_edge_old(
                I,
                edge_number,
                self.ps.vor_edge_position,
                self.ps.vor_edge_vertice,
                self.ps.vor_points,
                self.ps.vor_vertices,
                self.ps.vor_center,
                self.ps.vor_regions_vertices_number
                )

    @ti.func
    def _Voronoi_center_calculate_based_edge_old(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        edge_vertice:ti.template(),
        points:ti.template(),
        vertices:ti.template(),
        center:ti.template(),
        vertice_number:ti.template()
    ):
        if(self.ps.dim==2):
            if(edge_index[0]<edge_number):
                p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
                v1,v2=edge_vertice[edge_index][0],edge_vertice[edge_index][1]
                if(v1!=-1 and v2!=-1 and p1!=-1 and p2!=-1):
                    vertice_number[p1]+=1
                    vertice_number[p2]+=1
                    center[p1]+=(vertices[v1]+vertices[v2])/2
                    center[p2]+=(vertices[v1]+vertices[v2])/2
        else:
            print("Not implementation Error")

    @ti.func
    def _Voronoi_center_calculate_based_edge_2D(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_area:ti.template(),
        edge_center:ti.template(),
        edge_norm:ti.template(),
        center:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if(p1!=-1 and p2!=-1):
                region_volume_1=0.5*abs(ti.math.cross(edge_center[edge_index]-points[p1],edge_norm[edge_index]))
                region_volume_2=0.5*abs(ti.math.cross(edge_center[edge_index]-points[p2],edge_norm[edge_index]))
                pyramid_center_1=(edge_center[edge_index]*2+points[p1])/3
                pyramid_center_2=(edge_center[edge_index]*2+points[p2])/3
                if(self.ps.is_dynamic[p1]==self.ps.material_air and self.ps.is_dynamic[p2]==self.ps.material_fluid):
                    center[p1]+= region_volume_1*pyramid_center_1
                    center[p2]+= region_volume_2*(self.ps.x[p2]*0+pyramid_center_2*1)
                elif(self.ps.is_dynamic[p2]==self.ps.material_air and self.ps.is_dynamic[p1]==self.ps.material_fluid):
                    center[p1]+= region_volume_1*(self.ps.x[p1]*0+pyramid_center_1*1)
                    center[p2]+= region_volume_2*pyramid_center_2
                else:
                    center[p1]+= region_volume_1*pyramid_center_1
                    center[p2]+= region_volume_2*pyramid_center_2

    @ti.func
    def _Voronoi_center_calculate_based_edge_3D(
        self,
        edge_index:int,
        edge_number:int,
        edge_point:ti.template(),
        points:ti.template(),
        edge_area:ti.template(),
        edge_center:ti.template(),
        edge_norm:ti.template(),
        center:ti.template()
    ):
        if(edge_index[0]<edge_number):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            if(p1!=-1 and p2!=-1):
                dist=self.ps.x[p1]-self.ps.x[p2]
                if(dist.norm()>1e-10):
                    dist=dist/dist.norm()
                    region_volume_1=1.0/3*ti.math.dot(points[p1]-edge_center[edge_index],dist)*edge_area[edge_index]
                    pyramid_center_1=0.75*edge_center[edge_index]+0.25*points[p1]
                    region_volume_2=1.0/3*ti.math.dot(edge_center[edge_index]-points[p2],dist)*edge_area[edge_index]
                    pyramid_center_2=0.75*edge_center[edge_index]+0.25*points[p2]
                    center[p1]+= region_volume_1*pyramid_center_1
                    center[p2]+= region_volume_2*pyramid_center_2

#############################################################
### Not Callable: Find information for triangulation
#############################################################
# Explain: what they are store
#   vor_point_edge_number: the number of edge without -1
#   vor_point_edge_begin[I][i]: the begin of index of vertices for edge i related to points I
#   vor_point_edge_end[I][i]: the end of index of vertices for edge i related to points I
#   vor_point_point[I][i]: the index of points for edge i related to points I
#   vor_point_edge_sort[I]: sort of edge I

    def _Voronoi_calculate_Delauny(self):
        self.ps.vor_point_edge_number.fill(0)
        self.ps.vor_used.fill(0)
        self._Voronoi_calculate_edge_point_calculate_kernel()
        self._Voronoi_connect_vertice()
        self._Voronoi_calculate_dia_Via()

    @ti.kernel
    def _Voronoi_calculate_dia_Via(self):
        for I in ti.grouped(self.ps.vor_point_edge_number):
            if(self.ps.vor_point_edge_number[I]<3):
                self.ps.vor_point_edge_number[I]=0
            else:
                edge_number=self.ps.vor_point_edge_number[I]
                for i in range(edge_number):
                    next_i=(i+1)%edge_number
                    next_i=self.ps.vor_point_edge_sort[I][next_i]
                    now_i=self.ps.vor_point_edge_sort[I][i]
                    dia=self.ps.vor_vertices[self.ps.vor_point_edge_begin[I][next_i]]-self.ps.x[I]
                    self.ps.vor_dia_x[I][i]=dia[0]
                    self.ps.vor_dia_y[I][i]=dia[1]
                    self.ps.vor_Via[I][i]=abs(ti.math.cross(self.ps.x[self.ps.vor_point_point[I][now_i]]-self.ps.x[I],self.ps.x[self.ps.vor_point_point[I][next_i]]-self.ps.x[I]))/2
    @ti.kernel
    def _Voronoi_connect_vertice(self):
        for I in ti.grouped(self.ps.vor_point_edge_number):
            self._Voronoi_connect_vertice_func(I)

    @ti.func
    def _Voronoi_connect_vertice_func(self,I):
        if(self.ps.vor_point_edge_number[I]>10):
            print("self.ps.vor_point_edge_number[I]",I,self.ps.vor_point_edge_number[I])
        if(self.ps.vor_point_edge_number[I]!=0):
            self.ps.vor_point_edge_sort[I][0]=0
            now=0
            self.ps.vor_used[I][0]=1
            for i in range(1,self.ps.vor_point_edge_number[I]):
                not_find=1
                for j in range(self.ps.vor_point_edge_number[I]):
                    if(self.ps.vor_point_edge_begin[I][j]==self.ps.vor_point_edge_end[I][now] and self.ps.vor_used[I][j]==0):
                        now=j
                        not_find=0
                        break
                for j in range(self.ps.vor_point_edge_number[I]):
                    if(self.ps.vor_point_edge_end[I][j]==self.ps.vor_point_edge_end[I][now] and  self.ps.vor_used[I][j]==0):
                        tem=self.ps.vor_point_edge_begin[I][j]
                        self.ps.vor_point_edge_begin[I][j]=self.ps.vor_point_edge_end[I][j]
                        self.ps.vor_point_edge_end[I][j]=tem
                        now=j
                        not_find=0
                        break
                if(not_find==1):
                    self.ps.vor_point_edge_number[I]=0
                    break
                repeat=0
                for j in range(i):
                    if(self.ps.vor_point_edge_sort[I][j]==now):
                        print(j,i,now)
                        repeat=1
                        break
                if(repeat==1):
                    self.ps.vor_point_edge_number[I]=0
                    break
                self.ps.vor_point_edge_sort[I][i]=now
                self.ps.vor_used[I][now]=1


    @ti.kernel
    def _Voronoi_calculate_edge_point_calculate_kernel(self):
        for I in ti.grouped(self.ps.vor_edge_position):
            self._Voronoi_calculate_edge_point_calculate_func(
                I,
                self.ps.vor_edge_position,
                self.ps.vor_edge_vertice
            )

    @ti.func
    def _Voronoi_calculate_edge_point_calculate_func(
        self,
        edge_index:int,
        edge_point:ti.template(),
        edge_vertice:ti.template()
    ):
        if(self.ps.dim==2):
            p1,p2=edge_point[edge_index][0],edge_point[edge_index][1]
            v1,v2=edge_vertice[edge_index][0],edge_vertice[edge_index][1]
            if(v1!=-1 and v2!=-1 and p1!=-1 and p2!=-1 and (p1!=0 or p2!=0)):
                p1_ind = ti.atomic_add(self.ps.vor_point_edge_number[p1], 1)
                self.ps.vor_point_edge_begin[p1][p1_ind]=v1
                self.ps.vor_point_edge_end[p1][p1_ind]=v2
                self.ps.vor_point_point[p1][p1_ind]=p2
                p2_ind = ti.atomic_add(self.ps.vor_point_edge_number[p2], 1)
                self.ps.vor_point_edge_begin[p2][p2_ind]=v1
                self.ps.vor_point_edge_end[p2][p2_ind]=v2
                self.ps.vor_point_point[p2][p2_ind]=p1
        else:
            print("Not implementation Error")


####################################################
### Debug
###################################################
    @ti.kernel
    def print_info(self):
        for i in self.ps.vor_edge_position:
            ind1=self.ps.vor_edge_position[i][0]
            ind2=self.ps.vor_edge_position[i][1]
            vind1=self.ps.vor_edge_vertice[i][0]
            vind2=self.ps.vor_edge_vertice[i][1]
            if(ind1 != -1 and ind2!=-1 and vind1!=-1 and vind2!=-1):
                print(f"ti-edge:{i},index:{ind1},{ind2},pos:{self.ps.x[ind1]},{self.ps.x[ind2]},vertice-index",vind1,vind2,self.ps.vor_vertices[vind1],self.ps.vor_vertices[vind2])
            else:
                print(f"ti-edge:{i},index:{ind1},{ind2}")
