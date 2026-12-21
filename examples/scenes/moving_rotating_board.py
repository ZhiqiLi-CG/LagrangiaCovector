import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class moving_rotation(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("moving_rotation",self)
        self.velocity=50
        self.one_pass_time=(2.0-0.6)/self.velocity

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
    def solid_move_velocity_2D(self,pos,total_time,object_id):
        offset=ti.Vector([0.1,0.1])
        pass_number= int(total_time / self.one_pass_time)
        pass_time=total_time % self.one_pass_time
        center_position=0.0
        sign=0
        if(pass_number% 2==0):
            center_position=0.6+pass_time*self.velocity
            sign=1
        else:
            center_position=1.8-pass_time*self.velocity
            sign=-1
        vel=ti.Vector([0.0,0.0])
        if(object_id==1):
            new_pos=pos-offset
            new_pos_2D=ti.Vector([new_pos[0],new_pos[1]])-ti.Vector([center_position,0.5])
            vel=ti.Vector([-new_pos_2D[1],new_pos_2D[0]])
            if(vel.norm()>1e-10):
                vel=vel/vel.norm()
            vel=vel*(new_pos_2D).norm()*350*ti.cos(2*3.1415926*total_time/0.002)
            vel+=ti.Vector([self.velocity,0.0])*sign
        return vel

    @ti.func
    def remove_mark(self,pos,object_id):
        offset=ti.Vector([0.1,0.1])
        remove=0
        new_pos=pos-offset
        if(object_id==0):
            if(new_pos[0]>0.4-0.004 and new_pos[0]<0.6+0.002):
                if(new_pos[1]>0.49-0.004 and new_pos[1]<0.51+0.002):
                    remove=1
        return remove

    @ti.func
    def init_velocity_2D(self,pos,obj_id):
            return ti.Vector([0.0,0.0])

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
        if(obj_id==1):
            res=0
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

moving_rotation()
