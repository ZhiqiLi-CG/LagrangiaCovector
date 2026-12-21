import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class rotation_3D(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("rotation_3D",self)

    def init(self,path):
        super().init(path)

    @ti.func
    def init_velocity_3D(self,pos,object_id):
            return ti.Vector([0.0,0.0,0.0])

    @ti.func
    def init_color(self,pos,object_id):
        return ti.Vector([0,0,0]),0

    @ti.func
    def init_state(self,pos,object_id):
        res=3
        if(object_id==6):
            res = 0
        elif(object_id==7):
            res = 1
        return res

    @ti.func
    def solid_move_velocity_3D(self,pos,total_time,object_id):
        offset=ti.Vector([0.1,0.1,0.1])
        new_pos=pos-offset
        new_pos_2D=ti.Vector([new_pos[0],new_pos[1]])-ti.Vector([2.0,2.0])
        vel=ti.Vector([-new_pos_2D[1],new_pos_2D[0],0])
        if(vel.norm()>1e-10):
            vel=vel/vel.norm()
        vel=vel*(new_pos_2D).norm()*10.0
        return vel

    @ti.func
    def remove_mark(self,pos,object_id):
        offset=ti.Vector([0.1,0.1,0.1])
        remove=0
        if(object_id==7):
            board_start=ti.Vector([1.95-0.03, 0.5-0.03, 0.2-0.03])
            board_end=ti.Vector([2.05+0.03, 3.5+0.03, 2+0.03])
            new_pos=pos-offset
            if(new_pos[0]>board_start[0] and
               new_pos[1]>board_start[1] and
               new_pos[2]>board_start[2] and
                new_pos[0]<board_end[0] and
               new_pos[1]<board_end[1] and
               new_pos[2]<board_end[2]
                ):
                remove=1
        return remove

    @ti.func
    def boundary_correction(self,pos):
        offset=ti.Vector([0.1,0.1,0.1])
        min_x,max_x=0.09,3.84
        min_y,max_y=0.09,3.84
        min_z,max_z=0.11,1.9
        new_pos=pos-offset
        out_of_boundary=False
        norm_direction=ti.Vector([0.0,0.0,0.0])
        movement=0.0
        if(new_pos[0]<min_x):
            out_of_boundary=True
            movement=abs(min_x-new_pos[0])
            norm_direction=ti.Vector([1.0,0.0,0.0])
        elif(new_pos[0]>max_x):
            out_of_boundary=True
            movement=abs(max_x-new_pos[0])
            norm_direction=ti.Vector([-1.0,0.0,0.0])
        elif(new_pos[1]<min_y):
            out_of_boundary=True
            movement=abs(min_y-new_pos[1])
            norm_direction=ti.Vector([0.0,1.0,0.0])
        elif(new_pos[1]>max_y):
            out_of_boundary=True
            movement=abs(max_y-new_pos[1])
            norm_direction=ti.Vector([0.0,-1.0,0.0])
        elif(new_pos[2]<min_z):
            out_of_boundary=True
            movement=abs(min_z-new_pos[2])
            norm_direction=ti.Vector([0.0,0.0,1.0])
        elif(new_pos[2]>max_z):
            out_of_boundary=True
            movement=abs(max_z-new_pos[2])
            norm_direction=ti.Vector([0.0,0.0,-1.0])
        return out_of_boundary,norm_direction,movement

    @ti.func
    def boundary_check(self,pos):
        near1=(pos-self.start)-self.size*0.1
        near2=(self.end-pos)-self.size*0.1
        res=1
        for i in range(self.dim):
            if(near1[i]<0 or near2[i]<0):
                res=0
        return 1-res

rotation_3D()
