"""Shared internal geometry API. Runtime policy stays with the caller."""

from .cache import audit_data
from .contacts import contact_pairs, shells_intersect, triangle_contact
from .intersections import intersections
from .properties import face_properties, mass_properties
from .topology import components, csr_components, euler, mesh, topology, topology_csr

__all__ = [
    "audit_data", "components", "contact_pairs", "csr_components", "euler", "face_properties",
    "intersections", "mass_properties", "mesh", "shells_intersect", "topology", "topology_csr",
    "triangle_contact",
]
