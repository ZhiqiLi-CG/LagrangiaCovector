from datetime import datetime
from peripheral.writer import Writer


class Process:
    """Headless driver: advance the solver frame by frame and write one .vtu file per frame."""

    def __init__(self, particle_system, solver, writer_root="."):
        self.ps = particle_system
        self.solver = solver
        self.writer = Writer(particle_system, writer_root)

    def run(self, frames=None):
        """frames: number of .vtu files to write (the first one is the initial state); None = run until killed."""
        self.writer.write()
        while frames is None or self.writer.index < frames:
            t0 = datetime.now()
            self.solver.step()
            t1 = datetime.now()
            n = self.solver.num_step[None]
            print(f"frame {self.writer.index}: t = {self.ps.total_time[None]:.4f}, {self.ps.particle_actual_num[None]} particles, {n} substeps, {(t1 - t0).total_seconds() / n:.3f} s / substep")
            self.writer.write()
