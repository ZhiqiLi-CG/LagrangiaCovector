import numpy as np
import taichi as ti
import math
import json

@ti.data_oriented
class SceneInit:
    def __init__(self):
        pass
    def init(self,path):
        with open(path, "r") as f:
            self.config = json.load(f)
        if "FluidBlocks" in self.config:
            self.fluid_setting=self.config["FluidBlocks"][0]
        else:
            raise ValueError
        self.offset = ti.Vector(np.array(self.fluid_setting["translation"]))
        self.start = ti.Vector(np.array(self.fluid_setting["start"])) + self.offset
        self.end = ti.Vector(np.array(self.fluid_setting["end"])) + self.offset
        self.scale = ti.Vector(np.array(self.fluid_setting["scale"]))
        self.end=(self.end-self.start)*self.scale+self.start
        self.size=self.end-self.start
        self.dim = len(np.array(self.fluid_setting["start"]))

    @ti.kernel
    def update_boundary_corner(self, total_time:float,dt:float):
        # no-op hook; total_time and dt are unused
        pass

    @ti.func
    def set_fluid_velocity_manual_3D(self,pos,obj_id,total_time):
        return False,ti.Vector([0.0,0.0,0.0])

    @ti.func
    def set_fluid_velocity_manual_2D(self,pos,obj_id,total_time):
        return False,ti.Vector([0.0,0.0])

    @ti.func
    def remove_dynamic_particle(self,pos,obj_id):
        return 0

    @ti.func
    def boundary_set_manual(self,pos):
        return 0

    @ti.func
    def solid_move_velocity_2D(self,pos,total_time,object_id):
        return ti.Vector([0.0,0.0])

    @ti.func
    def solid_move_velocity_3D(self,pos,total_time,object_id):
        return ti.Vector([0.0,0.0,0.0])

    @ti.func
    def boundary_correction(self,pos):
        return False,ti.Vector([0.0,0.0]),0.0

    @ti.func
    def remove_mark(self,pos,object_id):
        return 0

    @ti.func
    def init_velocity_2D(self,pos,object_id):
        pass

    @ti.func
    def init_velocity_3D(self,pos,object_id):
        pass

    @ti.func
    def init_color(self,pos,object_id):
        pass

    @ti.func
    def init_state(self,pos,object_id):
        pass

    @ti.func
    def boundary_check(self,pos):
        pass

INIT_SCENE={  }
def register_scene(name,scene_init):
    if(name not in INIT_SCENE):
        INIT_SCENE[name]=scene_init
