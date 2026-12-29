//! Topological defect detection, Poincare–Hopf validation, and persistent homology.

pub mod defects;
pub mod delaunay_defects;
pub mod director_mesh;
pub mod disclination_density;
pub mod persistence;
pub mod plaquette_charge;
pub mod poincare_hopf;

pub use defects::{Defect, detect_defects};
pub use delaunay_defects::{DelaunayDefect, detect_defects_delaunay};
pub use director_mesh::{directors_to_frames, embed_director_as_frame};
pub use disclination_density::{
    DensityError, density_from_director, disclination_density, locate_defects_from_density,
    try_density_from_director, try_disclination_density, try_locate_defects_from_density,
};
pub use persistence::{PersistenceDiagram, PersistencePair, compute_persistence};
pub use poincare_hopf::validate_poincare_hopf;

pub use plaquette_charge::{PlaquetteCharge, try_plaquette_charge};
