import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class taylor_green(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("taylor_green",self)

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
        near1=(pos-self.start)<0.05
        near2=(self.end-pos)<0.05
        vel=ti.Vector([0.0,0.0])
        if(near1.any() or near2.any()):
            pass
        else:
            vel=self.add_taylor_green_vortex(pos)
        return vel

    @ti.func
    def add_taylor_green_vortex(self,pos):
        # https://www.iist.ac.in/sites/default/files/people/taylor_green.pdf
        offset=ti.Vector([0.+0.05,0.1+0.05])
        new_pos=pos-offset
        vel=0.05*ti.Vector([ti.sin(new_pos[0])* ti.cos(new_pos[1]),-ti.cos(new_pos[0])* ti.sin(new_pos[1])])
        return vel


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
        near1=(pos-self.start)<0.05
        near2=(self.end-pos)<0.05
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

taylor_green()
