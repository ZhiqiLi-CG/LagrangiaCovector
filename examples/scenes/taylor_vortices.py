import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class taylor_vortex(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("taylor_vortex",self)

    def init(self,path):
        super().init(path)

    @ti.func
    def boundary_set_manual(self,pos):
        res=0
        near1=(pos-self.start)<self.size*0.02
        near2=(self.end-pos)<self.size*0.02
        if(near1.any() or near2.any()):
            res=1
        return res

    @ti.func
    def init_velocity_2D(self,pos,obj_id):
            # https://thesis.library.caltech.edu/2246/5/HolaMS.pdf
            offset=ti.Vector([0.1+1.8,0.1+1.8])
            center_1=ti.Vector([0,-0.4061])+offset
            center_2=ti.Vector([0,0.4061])+offset
            L=0.3
            return -(self.add_vortex_2D_2(pos,center_1,L)+\
            self.add_vortex_2D_2(pos,center_2,L))


    @ti.func
    def init_color(self,pos,obj_id):
        ind=int(200*pos[0]/2.5)
        res=ti.Vector([0,0,0])
        res_scalar=0
        if(ind%2==0):
            res=ti.Vector([
                0,255,0
            ])
            res_scalar=20
        else:
            res=ti.Vector([
                255,0 , 0
            ])
            res_scalar=0
        return res,res_scalar

    @ti.func
    def init_state(self,pos,obj_id):
        res=1
        near1=(pos-self.start)<self.size*0.01
        near2=(self.end-pos)<self.size*0.01
        if(near1.any() or near2.any()):
            res=3
        return res

    @ti.func
    def add_vortex_2D_2(self,pos,center,L):
        d=(pos-center)
        length=d.norm()
        res=ti.Vector([0.0,0.0])
        res=ti.Vector([-d[1],d[0]])/L*ti.exp((1-(length/L)**2)/2)
        return res


    @ti.func
    def add_vortex_2D(self,pos,center,L):
        d=(pos-center)
        length=d.norm()
        res=ti.Vector([0.0,0.0])
        if(length<1e-6):
            res = ti.Vector([-d[1],d[0]])
        else:
            res = ti.Vector([-d[1],d[0]])/length* L**2/length*(1-ti.exp(-(length/L)**2))
        return res

taylor_vortex()
