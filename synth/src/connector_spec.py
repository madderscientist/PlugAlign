"""Shared connector dimensions, in mm. Importable in offline recipe tools."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    ref: str                 # photo family or drawing identifier
    grip: float              # half the X opening on the grasp land
    grasp_z: float           # leading end of the finger pads, from first contact
    end: float | None        # last section of the cable boot; None for cards
    sites: str               # space-separated equipment names
    thickness: float | None = None  # Y opening; None if not safe to pinch on Y
    symmetry: int = 1        # rotation order of mating pair; 0 = continuous
