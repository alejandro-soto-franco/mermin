//! Manufactured integer order-parameter grids; no microscopy data.
use mermin_topo::try_plaquette_charge;

fn main() {
    let (nx, ny) = (6, 5);
    for seed in 0..16 {
        let qxx: Vec<_> = (0..nx * ny)
            .map(|i| ((i * 13 + seed * 7 + 2) % 17) as f64 - 8.)
            .collect();
        let qxy: Vec<_> = (0..nx * ny)
            .map(|i| ((i * 7 + seed * 11 + 5) % 19) as f64 - 9.)
            .collect();
        for k in [1, 2, 4, 6] {
            for periodic in [false, true] {
                let out = try_plaquette_charge(&qxx, &qxy, nx, ny, k, 2., periodic).unwrap();
                for (i, q) in out.charge.iter().enumerate() {
                    println!("{seed},{k},{},{i},{:016x}", u8::from(periodic), q.to_bits());
                }
            }
        }
    }
}
