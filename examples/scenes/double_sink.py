import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class leak_3D_two_vortex(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("leak_3D_two_vortex",self)
        self.center1=ti.Vector([1.5,1.5])
        self.center2=ti.Vector([4.5,1.5])
        self.offset=ti.Vector([0.1,0.1,0.1])

        self.leak_radius=0.2
        self.magnitude_vortex=0.35
        self.radius_vortex=0.8
    def init(self,path):
        super().init(path)

    @ti.func
    def add_vortex_fake_3D(self,pos,center,L):
        d=(ti.Vector([pos[0],pos[1]])-center)
        length=d.norm()
        res=ti.Vector([0.0,0.0,0.0])
        if(length<1e-6):
            res = ti.Vector([-d[1],d[0],0])
        else:
            res = ti.Vector([-d[1],d[0],0])/length* L**2/length*(1-ti.exp(-(length/L)**2))
        return res

    @ti.func
    def init_velocity_3D(self,pos,object_id):
            vel=ti.Vector([0.0,0.0,0.0])
            if(object_id==7):
                vel= self.magnitude_vortex*self.add_vortex_fake_3D(
                    pos,
                    ti.Vector([self.offset[0],self.offset[1]])+self.center1,
                    self.radius_vortex
                )
                vel+= -self.magnitude_vortex*self.add_vortex_fake_3D(
                    pos,
                    ti.Vector([self.offset[0],self.offset[1]])+self.center2,
                    self.radius_vortex
                )
            return vel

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
        new_pos=pos-self.offset
        new_pos_2D=ti.Vector([new_pos[0],new_pos[1]])-ti.Vector([2.0,2.0])
        vel=ti.Vector([-new_pos_2D[1],new_pos_2D[0],0])
        if(vel.norm()>1e-10):
            vel=vel/vel.norm()
        vel=vel*(new_pos_2D).norm()*10.0
        return vel

    @ti.func
    def remove_mark(self,pos,object_id):

        remove=0
        if(object_id==1):
            new_pos=pos-self.offset
            new_pos_2D=ti.Vector([new_pos[0],new_pos[1]])
            if((new_pos_2D-self.center1).norm()<self.leak_radius):
                remove=1
            if((new_pos_2D-self.center2).norm()<self.leak_radius):
                remove=1
        return remove

    @ti.func
    def remove_dynamic_particle(self,pos,obj_id):
        res=0
        if(obj_id==7):
            if(pos[2]<0.08):
                res=1
        return res

    @ti.func
    def boundary_correction(self,pos):
        min_x,max_x=0.09,5.95
        min_y,max_y=0.09,2.95
        min_z,max_z=0.10,2.9
        new_pos=pos-self.offset
        new_pos_2D=ti.Vector([new_pos[0],new_pos[1]])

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
            if((new_pos_2D-self.center1).norm()>=self.leak_radius and
               (new_pos_2D-self.center2).norm()>=self.leak_radius):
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

leak_3D_two_vortex()
