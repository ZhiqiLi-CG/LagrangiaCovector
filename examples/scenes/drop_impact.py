import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class drop_impact(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("drop_impact",self)
    
    def init(self,path):
        super().init(path)

    @ti.func  
    def init_velocity_2D(self,pos,obj_id):
        vel=ti.Vector([0.0,0.0])
        if((pos-ti.Vector([0.2,0.145])).norm()<=0.0253):
            vel= ti.Vector([0.0,-3])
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
        state=1
        if(abs(pos[0]-0.05)<0.01 or abs(pos[0]-0.35)<0.01 or abs(pos[1]-0.05)<0.01):
            state=3

        return state
        
    @ti.func
    def remove_mark(self,pos,obj_id):
        remove=0
        if((pos-ti.Vector([0.2,0.145])).norm()>0.0253 and pos[1]>0.1 and (pos-ti.Vector([0.2,0.145])).norm()<0.05):
            remove=1
        return remove

    @ti.func
    def boundary_check(self,pos):
        return 0
    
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

drop_impact()
