import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class karman_vortex(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("karman_vortex",self)
        self.offset=ti.Vector([0.1,0.1])
        self.center=ti.Vector([11.12,1.512])+self.offset
        self.radius=0.12

    def init(self,path):
        super().init(path)

    @ti.func
    def set_fluid_velocity_manual_2D(self,pos,obj_id,total_time):
        vel=ti.Vector([10.0,0.0])
        set_manual=False
        if(pos[0]<1+total_time*10):
            set_manual=True
        return set_manual,vel

    @ti.func
    def boundary_set_manual(self,pos):
        res=0
        near1=(pos-self.start)<self.size*0.02
        near2=(self.end-pos)<self.size*0.02
        if(near1.any() or near2.any()):
            res=1
        return res
    @ti.func
    def remove_dynamic_particle(self,pos,obj_id):
        res=0
        if(obj_id==0):
            if((pos-self.center).norm()<=self.radius):
                res=1
            if(pos[0]>24):
                res=1
        return res

    @ti.func
    def remove_mark(self,pos,object_id):
        res = 0
        if(object_id==3):
            if((pos-self.center).norm()>self.radius):
                res=1
        if(object_id==0):
            if((pos-self.center).norm()<=self.radius):
                res=1
        return res

    @ti.func
    def init_velocity_2D(self,pos,obj_id):
        vel=ti.Vector([0.0,0.0])
        if(obj_id==0):
            vel=ti.Vector([10.0,0.0])
        return vel

    @ti.func
    def add_taylor_green_vortex(self,pos):
        # https://www.iist.ac.in/sites/default/files/people/taylor_green.pdf
        offset=ti.Vector([0.+0.05,0.1+0.05])
        new_pos=pos-offset
        vel=ti.Vector([ti.sin(new_pos[0])* ti.cos(new_pos[1]),-ti.cos(new_pos[0])* ti.sin(new_pos[1])])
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
        res=3
        if(obj_id==0):
            res=1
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

karman_vortex()
