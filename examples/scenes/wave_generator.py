import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class wave_generator(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("wave_generator",self)
        self.offset=ti.Vector([0.1,0.1,0.1])

        self.move_velocity=1
        self.move_length=1.0
        self.move_pass_time=self.move_length/self.move_velocity

        self.board_position= ti.field(float, shape=())

        self.center11=ti.Vector([2.0,0.25])
        self.center12=ti.Vector([2.0,0.75])
        self.center13=ti.Vector([2.0,1.25])
        self.center14=ti.Vector([2.0,1.75])

        self.center21=ti.Vector([3.0,0.25])
        self.center22=ti.Vector([3.0,0.75])
        self.center23=ti.Vector([3.0,1.25])
        self.center24=ti.Vector([3.0,1.75])

        self.center31=ti.Vector([2.5,0.5])
        self.center32=ti.Vector([2.5,1.0])
        self.center33=ti.Vector([2.5,1.5])

        self.cylinder_radius=0.1

    def init(self,path):
        super().init(path)

    @ti.func
    def remove_dynamic_particle(self,pos,obj_id):
        res=0
        new_pos=pos-self.offset
        new_pos_2D=ti.Vector([new_pos[0],new_pos[1]])
        if(obj_id==7):
            if(pos[0]<self.board_position[None]-0.02):
                res=1
        if(obj_id==7):
            if((new_pos_2D-self.center11).norm()<self.cylinder_radius-0.03):
                res=1
            if((new_pos_2D-self.center12).norm()<self.cylinder_radius-0.03):
                res=1
            if((new_pos_2D-self.center13).norm()<self.cylinder_radius-0.03):
                res=1
            if((new_pos_2D-self.center14).norm()<self.cylinder_radius-0.03):
                res=1

            if((new_pos_2D-self.center21).norm()<self.cylinder_radius-0.03):
                res=1
            if((new_pos_2D-self.center22).norm()<self.cylinder_radius-0.03):
                res=1
            if((new_pos_2D-self.center23).norm()<self.cylinder_radius-0.03):
                res=1
            if((new_pos_2D-self.center24).norm()<self.cylinder_radius-0.03):
                res=1

            if((new_pos_2D-self.center31).norm()<self.cylinder_radius-0.03):
                res=1
            if((new_pos_2D-self.center32).norm()<self.cylinder_radius-0.03):
                res=1
            if((new_pos_2D-self.center33).norm()<self.cylinder_radius-0.03):
                res=1
        return res

    @ti.func
    def init_velocity_3D(self,pos,object_id):
            vel=ti.Vector([0.0,0.0,0.0])
            return vel

    @ti.func
    def init_color(self,pos,object_id):
        return ti.Vector([0,0,0]),0

    @ti.func
    def init_state(self,pos,object_id):
        res=3
        if(object_id==22):
            res = 0
        elif(object_id==7):
            res = 1
        return res

    @ti.func
    def solid_move_velocity_3D(self,pos,total_time,object_id):
        pass_number=int(total_time/self.move_pass_time)
        time_in_pass=total_time%self.move_pass_time
        vel=ti.Vector([0.0,0.0,0.0])
        vel=self.move_velocity*ti.Vector([ti.sin(3.1415926/self.move_pass_time*total_time),0.0,0.0])
        self.board_position[None]=pos[0]
        return vel

    @ti.func
    def remove_mark(self,pos,object_id):
        remove=0
        new_pos=pos-self.offset
        new_pos_2D=ti.Vector([new_pos[0],new_pos[1]])
        if(object_id==81):
            if((new_pos_2D-self.center11).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center11).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==82):
            if((new_pos_2D-self.center12).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center12).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==83):
            if((new_pos_2D-self.center13).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center13).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==84):
            if((new_pos_2D-self.center14).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center14).norm()<self.cylinder_radius-0.12):
                remove=1


        if(object_id==91):
            if((new_pos_2D-self.center21).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center21).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==92):
            if((new_pos_2D-self.center22).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center22).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==93):
            if((new_pos_2D-self.center23).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center23).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==94):
            if((new_pos_2D-self.center24).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center24).norm()<self.cylinder_radius-0.12):
                remove=1


        if(object_id==71):
            if((new_pos_2D-self.center31).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center31).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==72):
            if((new_pos_2D-self.center32).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center32).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==73):
            if((new_pos_2D-self.center33).norm()>self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center33).norm()<self.cylinder_radius-0.12):
                remove=1

        if(object_id==7):
            if((new_pos_2D-self.center11).norm()<self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center12).norm()<self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center13).norm()<self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center14).norm()<self.cylinder_radius):
                remove=1

            if((new_pos_2D-self.center21).norm()<self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center22).norm()<self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center23).norm()<self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center24).norm()<self.cylinder_radius):
                remove=1

            if((new_pos_2D-self.center31).norm()<self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center32).norm()<self.cylinder_radius):
                remove=1
            if((new_pos_2D-self.center33).norm()<self.cylinder_radius):
                remove=1
        return remove

    @ti.func
    def boundary_correction(self,pos):
        min_x,max_x=0.09,3.95
        min_y,max_y=0.09,1.95
        min_z,max_z=0.10,1.5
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


wave_generator()
