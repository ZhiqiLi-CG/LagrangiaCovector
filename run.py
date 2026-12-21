"""Run one example of "Lagrangian Covector Fluid with Free Surface" (SIGGRAPH 2024).

    python run.py <example> [--frames N] [--output DIR] [--cpu]

Every example is a scene definition (examples/scenes/<scene>.py: initial velocity, solid motion, boundaries) plus a
configuration (examples/configs/<example>.json: domain, particle size, time step, flow-map length, fluid/solid blocks).
"""
import argparse
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# example name -> (scene module, default number of frames, what it shows)
EXAMPLES = {
    "leapfrog":              ("leapfrog",              450, "2D leapfrogging vortex pairs, our method (Fig. 6 bottom)"),
    "leapfrog_ppm":          ("leapfrog",              450, "2D leapfrogging vortex pairs, power-particle baseline (Fig. 6 top)"),
    "taylor_vortices":       ("taylor_vortices",        300, "2D Taylor vortices, our method (Fig. 16 right)"),
    "taylor_vortices_ppm":   ("taylor_vortices",        300, "2D Taylor vortices, power-particle baseline (Fig. 16 left)"),
    "taylor_green":          ("taylor_green",           800, "2D Taylor-Green vortices, our method (Fig. 10b)"),
    "taylor_green_ppm":      ("taylor_green",           800, "2D Taylor-Green vortices, power-particle baseline (Fig. 10a)"),
    "karman_vortex_street":  ("karman_vortex_street",  2300, "2D Karman vortex street behind a cylinder (Fig. 15)"),
    "moving_rotating_board": ("moving_rotating_board", 2000, "2D moving and rotating board (Fig. 5)"),
    "dam_break":             ("dam_break",              600, "3D dam break (Fig. 8)"),
    "single_sink":           ("single_sink",            160, "3D single sink (Fig. 12)"),
    "double_sink":           ("double_sink",            335, "3D double sink (Fig. 13, Fig. 17)"),
    "rotating_board":        ("rotating_board",        1000, "3D rotating board (Fig. 9)"),
    "wave_generator":        ("wave_generator",        900, "3D wave generator with cylindrical obstacles (Fig. 14)"),
    "drop_impact":           ("drop_impact",            60, "2D drop falling into still water, with the free-surface treatment (Fig. 11 right)"),
    "drop_impact_no_surface_treatment": ("drop_impact",   8, "same without the free-surface treatment (Fig. 11 left)"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="examples:\n" + "\n".join(f"  {k:22s} {v[2]}" for k, v in EXAMPLES.items()))
    parser.add_argument("example", choices=list(EXAMPLES))
    parser.add_argument("--frames", type=int, default=None, help="number of output frames (default: per example)")
    parser.add_argument("--output", default=None, help="output folder (default: output/<example>)")
    parser.add_argument("--cpu", action="store_true", help="run the Taichi kernels on the CPU")
    args = parser.parse_args()

    scene_module, default_frames, _ = EXAMPLES[args.example]
    scene_path = os.path.join(ROOT, "examples", "configs", args.example + ".json")
    output = args.output or os.path.join("output", args.example)
    frames = args.frames or default_frames

    import taichi as ti
    if args.cpu:
        ti.init(arch=ti.cpu)
    else:
        ti.init(arch=ti.gpu, device_memory_fraction=0.5)

    from particle.config_builder import SimConfig
    from particle.particle_system import ParticleSystem
    from peripheral.control_vis import Process
    importlib.import_module("examples.scenes." + scene_module)   # registers the scene under its "scene_name"

    config = SimConfig(scene_file_path=scene_path)
    ps = ParticleSystem(scene_path, config, backend="cpu" if args.cpu else "gpu")
    solver = ps.build_solver()
    solver.initialize()
    Process(ps, solver, writer_root=output).run(frames)


if __name__ == "__main__":
    main()
