import math
import taichi as ti
import numpy as np
import peripheral.scene_init
from peripheral.scene_init import SceneInit

@ti.data_oriented
class dam_break_3D(SceneInit):
    def __init__(self):
        super().__init__()
        peripheral.scene_init.register_scene("dam_break_3D",self)

    def init(self,path):
        super().init(path)

    @ti.func
    def init_velocity_3D(self,pos,object_id):
            center_1=ti.Vector([0.45,0.45,0.75])
            L=0.03
            return ti.Vector([0.0,0.0,0.0])

    @ti.func
    def init_color(self,pos,object_id):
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
    def init_state(self,pos,object_id):
        res=1
        if(object_id!=0):
            res=0
        return res

    @ti.func
    def boundary_correction(self,pos):
        offset=ti.Vector([0.1,0.1,0.1])
        min_x,max_x=0.09,1.88
        min_y,max_y=0.09,1.88
        min_z,max_z=0.09,1.9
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

    # w: vortex strength
    # rad: radius of torus
    # delta: thickness of torus
    # c: ring center position
    # unit_x, unit_y: the plane of the circle
    @ti.func
    def add_vortex_ring(
        self,
        w,
        rad,
        delta,
        c,
        unit_x,
        unit_y,
        pos,
        num_samples: int
    ):
        curve_length = (2 * math.pi * rad) / num_samples # each sample point has an associated length
        vf=ti.Vector([0.0 for i in range(3)])
        for l in range(num_samples):
            theta = l/num_samples * 2 * (math.pi)
            p_sampled = rad * (ti.cos(theta) * unit_x + ti.sin(theta) * unit_y) + c # position of the sample point
            p_diff = pos-p_sampled
            r = p_diff.norm()
            w_vector = w * (-ti.sin(theta) * unit_x + ti.cos(theta) * unit_y)
            vf += curve_length * (-1/(4 * math.pi * r ** 3) * (1-ti.exp(-(r/delta) ** 3))) * p_diff.cross(w_vector)
        return vf

dam_break_3D()
