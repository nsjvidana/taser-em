#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::consts::{C_0, EPS_0};
use crate::fdtd::{ElectricMaterial, PmlParameters};
use crate::mesh_loading::MeshConverter;
use crate::prelude::*;
use crate::prelude::{load_from_path, usize};
use crate::util::grid_cells_iter;
use crate::{into_par_iter, par_iter_mut};
use derive_more::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign};
use glamx::{Pose3, Vec3};
use ndarray::{Ix2, Ix3, indices};
use parry3d::bounding_volume::{Aabb, BoundingVolume};
use parry3d::partitioning::{Bvh, BvhBuildStrategy};
use parry3d::shape::SharedShape;
use std::num::NonZeroU32;
use std::path::Path;
use taser_em_shaders::fdtd::PmlCoefficients;
use taser_em_shaders::math::*;

#[derive(Clone, Debug, Default)]
/// Regions where a certain [`ElectricMaterial`] is present in a grid, stored as generic shapes.
pub struct MaterialRegions {
    pub regions: Vec<MaterialRegion>,
    /// A transformation applied to all regions as an entire scene.
    pub scene_pose: Pose3,
}

impl MaterialRegions {
    pub fn new() -> Self { Self::default() }

    /// Utility function that uses [`MaterialRegions::load_path_as_regions`] to load a mesh at `path`
    /// as a trimesh region using helpful [`TriMeshFlags`].
    ///
    /// `mesh_path` must contain a mesh whose face indices are **oriented**.
    pub fn load_trimesh_regions(
        &mut self,
        material: ElectricMaterial,
        mesh_path: impl AsRef<Path>,
        scale: Vec3,
    ) -> Result<&mut [MaterialRegion], Error> {
        self.load_path_as_regions(
            material,
            mesh_path,
            &MeshConverter::TriMeshWithFlags(TriMeshFlags::ORIENTED | TriMeshFlags::FIX_INTERNAL_EDGES),
            scale
        )
    }


    /// Loads a scene of meshes/objects from `path` and appends it to `self` as a
    /// collection of [`MaterialRegion`].
    /// Returns mutable slice of the newly-added [`MaterialRegion`]s stored in `self`.
    ///
    /// The transforms of objects in scene at `path` are assumed to be world-space, thus the `pose` field
    /// of the new [`MaterialRegion`]s will be the poses of the objects as described in the file
    /// at `path`.
    pub fn load_path_as_regions(
        &mut self,
        material: ElectricMaterial,
        path: impl AsRef<Path>,
        converter: &MeshConverter,
        scale: Vec3,
    ) -> Result<&mut [MaterialRegion], Error> {
        let shapes = load_from_path(path, converter, scale)?
            .into_iter()
            .map(|v| v.map_err(Error::from))
            .collect::<Result<Vec<_>, _>>()?;
        let new_regions_start = self.regions.len();
        self.regions
            .extend(
                shapes.into_iter()
                    .map(|loaded_shape| {
                        MaterialRegion {
                            shape: loaded_shape.shape,
                            pose: loaded_shape.pose,
                            material,
                            #[cfg(feature = "render")]
                            mesh: Some(RegionMesh {
                                vertices: loaded_shape.raw_mesh.vertices
                                    .into_iter()
                                    .map(|arr| Vec3::from_array(arr) * scale)
                                    .collect(),
                                indices: loaded_shape.raw_mesh.faces,
                            })
                        }
                    })
            );

        Ok(&mut self.regions[new_regions_start..])
    }

    pub fn compute_bounding_box(&self) -> Aabb {
        let aabbs = self.regions
            .iter()
            .map(|r | r.shape.compute_aabb(&(self.scene_pose * r.pose)))
            .collect::<Vec<_>>();

        let mut full_bb = Aabb::new_invalid();
        for bb in aabbs.iter() {
            full_bb.merge(bb);
        }
        full_bb
    }
}

#[derive(Clone, Debug)]
pub struct MaterialRegion {
    pub shape: SharedShape,
    pub pose: Pose3,
    pub material: ElectricMaterial,
    #[cfg(feature = "render")]
    pub mesh: Option<RegionMesh>,
}

impl MaterialRegion {
    pub fn new(shape: SharedShape, pose: Pose3, material: ElectricMaterial) -> Self {
        #[cfg(feature = "render")]
        let mesh = crate::util::generate_mesh(&*shape)
            .map(|(vertices, indices)| RegionMesh { vertices, indices });
        Self {
            shape,
            pose,
            material,
            #[cfg(feature = "render")]
            mesh,
        }
    }
}

#[cfg(feature = "render")]
#[derive(Clone, Debug)]
pub struct RegionMesh {
    pub vertices: Vec<Vec3>,
    pub indices: Vec<[u32; 3]>,
}

/// The materials in a Yee Grid. It's the output of functions like [`MaterialRegions::material_yee_grid`].
#[derive(Clone, Debug)]
pub struct YeeGridMaterials {
    pub n_cells: GridIndex,
    pub cell_size: Vect,
    pub materials: Vec<YeeCellMaterials>,
    /// The material applied to cells that don't intersect with any material regions.
    pub default_mat: ElectricMaterial,
    /// The translation applied to all objects in a [`MaterialRegions`] to center them on a Yee grid.
    pub world_to_grid: Vec3,
}

impl YeeGridMaterials {
    /// Spatial offset of each component in the Dn field at each cell
    pub const DN_OFFSETS: [Vec3; MAX_DIM] = [
        Vec3::new(0.5, 0. , 0. ),
        Vec3::new(0. , 0.5, 0. ),
        Vec3::new(0. , 0. , 0.5),
    ];
    /// Spatial offset of each component in the H field at each cell
    pub const H_OFFSETS: [Vec3; MAX_DIM] = [
        Vec3::new(0. , 0.5, 0.5),
        Vec3::new(0.5, 0. , 0.5),
        Vec3::new(0.5, 0.5, 0. ),
    ];

    /// Compute a material grid with the dimensions of `n_cells` by sampling material regions.
    ///
    /// `world_to_grid` gets applied to the translation of all `regions` internally before they get discretized.
    ///
    /// # How it Works
    /// The grid spans from the world space origin to the grid extents (`cell_size * custom_n_cells`), in world space,
    /// with the **out-most layer of cells being boundary cells**.
    ///
    /// With `world_to_grid` applied to each region, point-intersection tests with each region are done with
    /// the physical positions of each vector component in the grid (using [`SharedShape::contains_point`]).
    /// Components that don't intersect with any regions are assigned `default_mat`.
    ///
    /// ## Region Intersections
    /// Whether a region is in the grid will depend on the dimension:
    /// - 1D: Only parts of `regions` intersecting with the Z axis after `world_to_grid` is applied.
    /// - 2D: Only parts of `regions` intersecting with the X-Y plane after `world_to_grid` is applied.
    /// - 3D: Only parts of `regions` that end up inside the 3D grid after `world_to_grid` is applied.
    pub fn new_material_grid(
        n_cells: GridIndex,
        cell_size: Vect,
        world_to_grid: Vec3,
        regions: &MaterialRegions,
        default_mat: ElectricMaterial,
    ) -> Self {
        let cell_count = n_cells.n_cells_to_3d().element_product() as usize;
        let cell_size3 = cell_size.to_3d(Vec3::ZERO);

        let centered_scene_pose = regions.scene_pose.append_translation(world_to_grid);

        let regions_transformed = regions.regions.iter()
            .map(|r| {
                let p = centered_scene_pose * r.pose;
                (&r.shape, p, r.material)
            })
            .collect::<Vec<_>>();

        let aabbs = regions_transformed
            .iter()
            .map(|(shape, pose, _)| shape.compute_aabb(pose))
            .collect::<Vec<_>>();
        let bvh = Bvh::from_leaves(BvhBuildStrategy::Ploc, &aabbs);
        let cell_aabb = Aabb::from_half_extents(Vec3::ZERO, cell_size3 / 2.);
        let half_cell_diag = cell_size.length() / 2.;

        let mat_at_pt = |pt, axis: Axis, is_de: bool| {
            let aabb = cell_aabb.translated(pt);
            bvh
                .intersect_aabb(&aabb)
                .find_map(|i| {
                    let (shape, pose, mat) = &regions_transformed[i as usize];
                    let surface_check = mat.sig[axis].is_infinite();
                    let proj_surf =
                        if surface_check {
                            shape.project_point_with_max_dist(pose, pt, false, half_cell_diag)
                        }
                        else { None };
                    let at_surface = proj_surf
                        .is_some_and(|proj|
                            aabb.contains_local_point(Vect::from_vec3(proj.point).to_3d(Vec3::ZERO))
                        );
                    let inside_region = shape.contains_point(pose, pt);

                    if at_surface && mat.sig[axis].is_infinite() { // at PEC surface
                        let ray = parry3d::query::Ray::new(pt, proj_surf.unwrap().point - pt);
                        let normal = shape
                            .cast_ray_and_get_normal(pose, &ray, half_cell_diag, false)
                            .map(|inter| inter.normal)?;

                        // Vector field conditions at a PEC surface:
                        // - H components orthogonal to PEC surface are `0.`
                        // - En components tangential to PEC surface are `0.`
                        let component_dir = axis.to_vec3();
                        let angle = component_dir.angle_between(normal);
                        let angle_to_normal = angle.min(core::f32::consts::PI - angle);
                        (is_de && (angle_to_normal - core::f32::consts::FRAC_PI_2).abs() < parry3d::math::DEFAULT_EPSILON ||
                            !is_de && angle_to_normal < parry3d::math::DEFAULT_EPSILON)
                            .then_some(*mat)
                    }
                    else if inside_region { Some(*mat) }
                    else { None } // not inside region nor at PEC surface
                })
                .unwrap_or(default_mat)
        };

        let h_offsets = Self::H_OFFSETS.map(|v| v * cell_size3);
        let dn_offsets = Self::DN_OFFSETS.map(|v| v * cell_size3);
        let mats = into_par_iter!((0..cell_count))
            .map(|i| {
                let grid_idx = GridIndex::from_flat_idx(i as u32, n_cells);
                let pos = (grid_idx.as_vect() * cell_size).to_3d(Vec3::ZERO);
                YeeCellMaterials {
                    dn: std::array::from_fn(|i|
                        mat_at_pt(pos + dn_offsets[i], Axis::ALL_AXES[i], true)
                    ),
                    h: std::array::from_fn(|i|
                        mat_at_pt(pos + h_offsets[i], Axis::ALL_AXES[i], false)
                    ),
                }
            })
            .collect::<Vec<_>>();

        Self {
            n_cells,
            cell_size,
            materials: mats,
            default_mat,
            world_to_grid,
        }
    }

    /// Constructs a lower-resolution version of this grid. Resolution is reduced by a factor of `downscale_factor`
    /// using a box filter to smooth out values.
    pub fn downscaled(
        &self,
        downscale_factor: NonZeroU32,
    ) -> YeeGridMaterials {
        let downscale_factor = downscale_factor.get();

        let n_cells = self.n_cells.div_ceil(GridIndex::splat(downscale_factor));
        let cell_size = self.cell_size * downscale_factor as f32;

        let kernel_cells = grid_cells_iter(GridIndex::splat(downscale_factor)).collect::<Vec<_>>();
        let fine_n_cells = self.n_cells;
        let fine_n_cells3 = fine_n_cells.n_cells_to_3d();
        let cell_count = n_cells.element_product() as usize;
        let remove_pec = |cmps: &mut [ElectricMaterial; MAX_DIM]| {
            let mut n_pec = USizeVec3::ZERO;
            cmps
                .iter_mut()
                .for_each(|m| {
                    m.sig = Vec3::from_array(
                        std::array::from_fn(|i|
                            if m.sig[i].is_infinite() {
                                n_pec[i] += 1;
                                self.default_mat.sig[i]
                            } else { m.sig[i] }
                        )
                    );
                });
            n_pec
        };
        let materials = into_par_iter!(0..cell_count)
            .map(|coarse_idx| {
                let subcell_fine = GridIndex::from_flat_idx(coarse_idx as u32, n_cells) * downscale_factor;
                let mut mat_sum = YeeCellMaterials::ZERO;
                let mut n_sums = 0;
                let mut n_pec_h = USizeVec3::ZERO;
                let mut n_pec_dn = USizeVec3::ZERO;
                for k_cell_offset in kernel_cells.iter() {
                    let fine_cell = subcell_fine + k_cell_offset;
                    let fine_cell3 = fine_cell.cell_idx_to_3d();
                    if fine_cell3.cmplt(fine_n_cells3).all() {
                        let fine_idx = fine_cell.to_flat_idx(fine_n_cells) as usize;
                        let mut mat = self.materials[fine_idx];
                        let pec_count_h = remove_pec(&mut mat.h);
                        let pec_count_dn = remove_pec(&mut mat.dn);
                        n_pec_h += pec_count_h;
                        n_pec_dn += pec_count_dn;
                        mat_sum = mat_sum + mat;
                        n_sums += 1;
                    }
                }
                // enable PEC for components w/ at least half its test points being PEC
                let half_n_sums = n_sums / 2;
                for (i, mat) in mat_sum.h.iter_mut().enumerate() {
                    if n_pec_h[i] >= half_n_sums { mat.sig[i] = Real::INFINITY; }
                }
                for (i, mat) in mat_sum.dn.iter_mut().enumerate() {
                    if n_pec_dn[i] >= half_n_sums { mat.sig[i] = Real::INFINITY; }
                }
                mat_sum / (n_sums as f32)
            })
            .collect::<Vec<_>>();

        YeeGridMaterials {
            n_cells,
            cell_size,
            materials,
            default_mat: self.default_mat,
            world_to_grid: self.world_to_grid,
        }
    }
}

/// The material present at each vector component
#[derive(Copy, Clone, Debug)]
pub struct YeeCellMaterials {
    /// Material at Dn and En components
    pub dn: [ElectricMaterial; MAX_DIM],
    /// Material at H components
    pub h: [ElectricMaterial; MAX_DIM],
}

impl YeeCellMaterials {
    pub const FREE_SPACE: Self = Self {
        dn: [ElectricMaterial::FREE_SPACE; MAX_DIM],
        h: [ElectricMaterial::FREE_SPACE; MAX_DIM],
    };

    pub const ZERO: Self = Self {
        dn: [ElectricMaterial::ZERO; MAX_DIM],
        h: [ElectricMaterial::ZERO; MAX_DIM],
    };
}

impl core::ops::Add for YeeCellMaterials {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            dn: core::array::from_fn(|i|
                self.dn[i] + rhs.dn[i]
            ),
            h: core::array::from_fn(|i|
                self.h[i] + rhs.h[i]
            ),
        }
    }
}

impl core::ops::Div<Real> for YeeCellMaterials {
    type Output = Self;

    fn div(self, rhs: Real) -> Self::Output {
        Self {
            dn: core::array::from_fn(|i|
                self.dn[i] / rhs
            ),
            h: core::array::from_fn(|i|
                self.h[i] / rhs
            ),
        }
    }
}

/// Grid of PML update coefficients for FDTD using Yee Grid
#[derive(Clone, Debug)]
pub struct PmlCoefficientsGrid {
    /// Dimensions of grid
    pub n_cells: GridIndex,
    /// Grid's update coefficients in a flattened array.
    pub coeffs: Vec<PmlCoefficients>,
    pub world_to_grid: Vec3,
}

impl PmlCoefficientsGrid {
    /// Voxelize material regions and compute PML update coefficients.
    ///
    /// `n_cells_inner` is the dimensions of the sub-grid that is encapsulated by the PML.
    pub fn new(
        grid_mats: &YeeGridMaterials,
        pml_parameters: PmlParameters,
        dt: Real
    ) -> Self {
        let PmlParameters {
            widths: pml_widths,
            sig_max: pml_sig_max,
            grading_order: pml_grading_order,
            ..
        } = pml_parameters;
        let n_cells = grid_mats.n_cells;
        let n_cells3 = n_cells.n_cells_to_3d();

        let YeeGridMaterials {
            n_cells: _n_cells,
            materials: mats,
            world_to_grid,
            ..
        } = grid_mats;

        // PML conductivity terms (1D slices along each axis)
        let sig: [Vec<Real>; MAX_DIM] = Axis::ALL_AXES.map(|axis| {
            const HALF_CELL: Index = 1;
            const ONE_CELL: Index = HALF_CELL*2;
            let n_axis2x = n_cells3[axis]*2;
            let hi_end = (n_axis2x - 1).saturating_sub(ONE_CELL);
            let lo_end = ONE_CELL;
            into_par_iter!(0..n_axis2x)
                .map(|i| {
                    if i < lo_end || i > hi_end { return 0. }
                    let lo_dist = i.abs_diff(lo_end) as Real;
                    let hi_dist = i.abs_diff(hi_end) as Real;
                    let lo_t = (1. - lo_dist / (pml_widths.get_or_zero(axis).lo*2) as Real)
                        .clamp(0., 1.);
                    let hi_t = (1. - hi_dist / (pml_widths.get_or_zero(axis).hi*2) as Real)
                        .clamp(0., 1.);
                    let sig = pml_sig_max * (lo_t + hi_t)
                        .powi(pml_grading_order.get());
                    if sig.is_finite() { sig } else { 0. }
                })
                .collect()
        });

        let cell_count = n_cells3.element_product() as usize;
        let mut coeffs = vec![PmlCoefficients::default(); cell_count];
        let inv_dt = dt.recip();
        let c0_dt = C_0 * dt;
        par_iter_mut!(coeffs)
            .enumerate()
            .for_each(|(idx, coeff)| {
                let cell_idx = GridIndex::from_flat_idx(idx as u32, n_cells);
                
                let cell_materials = mats[idx];

                // Stagger indexing the conductivities as per the Yee grid staggering
                let idx_2x = (cell_idx * 2).cell_idx_to_3d().as_usizevec3();
                let dn_sigs: [Vec3; MAX_DIM] = core::array::from_fn(|axis_i| {
                    let mut sig_idx = idx_2x;
                        sig_idx[axis_i] += 1;
                    Vec3::new(
                        sig[0][sig_idx.x],
                        sig[1][sig_idx.y],
                        sig[2][sig_idx.z],
                    )
                });
                let h_sigs: [Vec3; MAX_DIM] = core::array::from_fn(|axis_i| {
                    let mut sig_idx = idx_2x + 1;
                        sig_idx[axis_i] -= 1;
                    Vec3::new(
                        sig[0][sig_idx.x],
                        sig[1][sig_idx.y],
                        sig[2][sig_idx.z],
                    )
                });

                for axis in Axis::ALL_AXES {
                    let axis_i = axis as usize;
                    let axis1 = axis.permute();
                    let axis2 = axis1.permute();

                    // H update coefficients
                    let h_mat = &cell_materials.h[axis_i];
                    if h_mat.sig[axis].is_infinite() {
                        coeff.h1[axis] = PmlCoefficients::PEC.h1[axis];
                        coeff.h2[axis] = PmlCoefficients::PEC.h2[axis];
                        coeff.h3[axis] = PmlCoefficients::PEC.h3[axis];
                        #[cfg(any(feature = "dim2", feature = "dim3"))]
                        {
                            coeff.h4[axis] = PmlCoefficients::PEC.h4[axis];
                        }
                    }
                    else {
                        let h_sigs_axis = h_sigs[axis_i];
                        let coeff_term0 = (
                            inv_dt + ((h_sigs_axis[axis1] + h_sigs_axis[axis2]) / (2. * EPS_0)) +
                                ((h_sigs_axis[axis1] * h_sigs_axis[axis2] * dt) / (4. * EPS_0 * EPS_0))
                        ).recip();
                        let inv_mu_r_axis = h_mat.mu_r[axis].recip();
                        coeff.h1[axis] = coeff_term0 * (
                            inv_dt - ((h_sigs_axis[axis1] + h_sigs_axis[axis2]) / (2. * EPS_0)) -
                                ((h_sigs_axis[axis1] * h_sigs_axis[axis2] * dt) / (4. * EPS_0 * EPS_0))
                        );
                        coeff.h2[axis] = -coeff_term0 * C_0 * inv_mu_r_axis;
                        coeff.h3[axis] = -coeff_term0 * c0_dt * h_sigs_axis[axis] / EPS_0 * inv_mu_r_axis;
                        #[cfg(any(feature = "dim2", feature = "dim3"))]
                        {
                            coeff.h4[axis] = -coeff_term0 * (dt / (EPS_0 * EPS_0)) * h_sigs_axis[axis1] * h_sigs_axis[axis2];
                        }
                    }

                    // Dn/En update coefficients
                    let dn_mat = &cell_materials.dn[axis_i];
                    if dn_mat.sig[axis].is_infinite() {
                        coeff.dn1[axis] = PmlCoefficients::PEC.dn1[axis];
                        coeff.dn2[axis] = PmlCoefficients::PEC.dn2[axis];
                        coeff.dn_loss1[axis] = PmlCoefficients::PEC.dn_loss1[axis];
                        coeff.dn_loss2[axis] = PmlCoefficients::PEC.dn_loss2[axis];
                        coeff.dn3[axis] = PmlCoefficients::PEC.dn3[axis];
                        #[cfg(any(feature = "dim2", feature = "dim3"))]
                        {
                            coeff.dn4[axis] = PmlCoefficients::PEC.dn4[axis];
                        }
                        coeff.en1[axis] = PmlCoefficients::PEC.en1[axis];
                    }
                    else {
                        let dn_sigs_axis = dn_sigs[axis_i];
                        let coeff_term0 = (
                            inv_dt + ((dn_sigs_axis[axis1] + dn_sigs_axis[axis2]) / (2. * EPS_0)) +
                                ((dn_sigs_axis[axis1] * dn_sigs_axis[axis2] * dt) / (4. * EPS_0 * EPS_0))
                        ).recip();
                        let mat_sig_axis = dn_mat.sig[axis];
                        coeff.dn1[axis] = coeff_term0 * (
                            inv_dt - ((dn_sigs_axis[axis1] + dn_sigs_axis[axis2]) / (2. * EPS_0)) -
                                ((dn_sigs_axis[axis1] * dn_sigs_axis[axis2] * dt) / (4. * EPS_0 * EPS_0))
                        );
                        coeff.dn2[axis] = coeff_term0 * C_0;
                        coeff.dn_loss1[axis] = -coeff_term0 * mat_sig_axis / EPS_0;
                        coeff.dn_loss2[axis] = -coeff_term0 * dn_sigs_axis[axis] * mat_sig_axis * dt / (EPS_0 * EPS_0);
                        coeff.dn3[axis] = coeff_term0 * c0_dt * dn_sigs_axis[axis] / EPS_0;
                        #[cfg(any(feature = "dim2", feature = "dim3"))]
                        {
                            coeff.dn4[axis] = -coeff_term0 * (dt / (EPS_0 * EPS_0)) * dn_sigs_axis[axis1] * dn_sigs_axis[axis2];
                        }
                        coeff.en1[axis] = dn_mat.eps_r[axis].recip();
                    }
                }
            });

        Self { n_cells, coeffs, world_to_grid: *world_to_grid }
    }
}

/// The widths of layers of cells at the boundary of the simulation. (e.g. PMLs)
///
/// Stores the widths of a layer at the "low-end" and "high-ends" on each axis.
#[derive(Copy, Clone, Debug, Default)]
pub struct LayerWidths {
    pub widths: [LoHiWidths; DIM]
}

impl LayerWidths {
    pub const ZERO: Self = Self { widths: [LoHiWidths::ZERO; DIM] };

    /// [`LayerWidths`] with `lo` and `hi` widths along all spatial axes set to `width`.
    #[inline]
    pub const fn splat_spatial(width: Index) -> Self {
        Self { widths: [LoHiWidths::splat(width); DIM] }
    }

    /// Tries to get widths along an axis. If `axis` isn't spatial, return [`LoHiWidths::ZERO`].
    #[inline]
    pub fn get_or_zero(&self, axis: Axis) -> LoHiWidths {
        if let Ok(s_axis) = SpatialAxis::try_from(axis) { self[s_axis] }
        else { LoHiWidths::ZERO }
    }

    /// Use index operator to index with a [`SpatialAxis`] (no extra checks)
    #[inline]
    pub fn get(&self, axis: Axis) -> Option<&LoHiWidths> {
        Some(&self[SpatialAxis::try_from(axis).ok()?])
    }

    /// Use index operator to index with a [`SpatialAxis`] (no extra checks)
    #[inline]
    pub fn get_mut(&mut self, axis: Axis) -> Option<&mut LoHiWidths> {
        Some(&mut self[SpatialAxis::try_from(axis).ok()?])
    }

    /// Adds `self` with `n_cells`, where `n_cells` is the dimensions of a grid.
    pub fn sum_with_n_cells(&self, mut n_cells: GridIndex) -> GridIndex {
        self.iter_spatial_axes()
            .for_each(|(axis, widths)| n_cells[axis] += widths.lo + widths.hi);
        n_cells
    }

    /// Returns `self` with widths along `spatial_axis` set to `widths`
    pub fn with_axis_widths(mut self, spatial_axis: SpatialAxis, widths: LoHiWidths) -> Self {
        self[spatial_axis] = widths;
        self
    }

    #[inline]
    pub fn iter_spatial_axes(&self) -> impl Iterator<Item = (SpatialAxis, &LoHiWidths)> {
        SpatialAxis::ALL_SPATIAL.into_iter().zip(self.widths.iter())
    }
}

impl core::ops::AddAssign for LayerWidths {
    fn add_assign(&mut self, rhs: Self) { *self = *self + rhs; }
}

impl core::ops::Add for LayerWidths {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            widths: core::array::from_fn(|i| {
                LoHiWidths {
                    lo: self.widths[i].lo + rhs.widths[i].lo,
                    hi: self.widths[i].hi + rhs.widths[i].hi,
                }
            })
        }
    }
}

impl core::ops::SubAssign for LayerWidths {
    fn sub_assign(&mut self, rhs: Self) { *self = *self - rhs; }
}

impl core::ops::Sub for LayerWidths {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            widths: core::array::from_fn(|i| {
                LoHiWidths {
                    lo: self.widths[i].lo - rhs.widths[i].lo,
                    hi: self.widths[i].hi - rhs.widths[i].hi,
                }
            })
        }
    }
}

impl core::ops::Index<SpatialAxis> for LayerWidths {
    type Output = LoHiWidths;
    #[inline]
    fn index(&self, index: SpatialAxis) -> &Self::Output { &self.widths[index as usize] }
}

impl core::ops::IndexMut<SpatialAxis> for LayerWidths {
    #[inline]
    fn index_mut(&mut self, index: SpatialAxis) -> &mut Self::Output { &mut self.widths[index as usize] }
}

/// Widths of a layer on the lo- and hi- ends along an axis.
///
/// Used by [`LayerWidths`]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[derive(Add, AddAssign, Sub, SubAssign, Mul, MulAssign, Div, DivAssign)]
pub struct LoHiWidths {
    pub lo: Index,
    pub hi: Index,
}

impl LoHiWidths {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };

    #[inline]
    pub const fn splat(width: Index) -> Self {
        Self {
            lo: width,
            hi: width,
        }
    }

    #[inline]
    pub const fn with_lo(mut self, lo: Index) -> Self {
        self.lo = lo;
        self
    }

    #[inline]
    pub const fn with_hi(mut self, hi: Index) -> Self {
        self.hi = hi;
        self
    }
}

/// Contains info on size of a grid and world-to-grid transform for the grid.
#[derive(Copy, Clone, Debug)]
pub struct GridSizing {
    /// Size of each cell in the grid
    pub cell_size: Vect,
    /// Grid dimensions in cells
    pub n_cells: GridIndex,
    /// Translation that brings simulation objects (e.g. [`MaterialRegion`], [`Source`]) from world-space
    /// to grid-space.
    ///
    /// World-space typically includes all user inputs that are transformations / positions
    pub world_to_grid: Vec3,
}

impl GridSizing {
    pub fn is_inside_simulation(&self, cell_idx: GridIndex) -> bool {
        cell_idx.cmpgt(GridIndex::ZERO).all() && cell_idx.cmplt(self.n_cells - 1).all()
    }
}

/// Coordinates in world-space, grid-space, or grid indices
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Coordinates {
    /// World-space posiiton
    World(Vect),
    /// Grid-space position
    Grid(Vect),
    /// Grid index
    CellIndex(GridIndex),
}

impl Coordinates {
    /// `self` as a position in world-space
    pub fn world_pos(&self, grid_sizing: &GridSizing) -> Vect {
        match self {
            Coordinates::World(pos) => *pos,
            Coordinates::Grid(pos) => pos - Vect::from_vec3(grid_sizing.world_to_grid),
            Coordinates::CellIndex(idx) =>
                idx.as_vect() * grid_sizing.cell_size - Vect::from_vec3(grid_sizing.world_to_grid),
        }
    }

    /// `self` as a position in grid-space
    pub fn grid_pos(&self, grid_sizing: &GridSizing) -> Vect {
        match self {
            Coordinates::World(pos) => pos + Vect::from_vec3(grid_sizing.world_to_grid),
            Coordinates::Grid(pos) => *pos,
            Coordinates::CellIndex(idx) => idx.as_vect(),
        }
    }

    /// `self` as an index of a grid cell
    pub fn cell_idx(&self, grid_sizing: &GridSizing) -> GridIndex {
        match self {
            Coordinates::CellIndex(idx) => *idx,
            Coordinates::World(..) | Coordinates::Grid(..) =>
                (self.grid_pos(grid_sizing) / grid_sizing.cell_size)
                    .round()
                    .as_grid_index(),
        }
    }
}

impl From<GridIndex> for Coordinates {
    /// Creates a [`CellIndex`](Self::CellIndex) from `idx`
    fn from(idx: GridIndex) -> Self { Self::CellIndex(idx) }
}

// TODO: use this type in PowerFluxDftSensor.size
/// A size of something represented either in grid cells or meters
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Size {
    /// Size in meters
    Meters(Vect),
    /// Size in grid cells
    Cells(GridIndex),
}

impl From<Vect> for Size {
    fn from(v: Vect) -> Self { Self::Meters(v) }
}

impl From<GridIndex> for Size {
    fn from(idx: GridIndex) -> Self { Self::Cells(idx) }
}

impl Size {
    pub fn meters(&self, grid_sizing: &GridSizing) -> Vect {
        match self {
            Size::Meters(v) => *v,
            Size::Cells(idx) => idx.as_vect() * grid_sizing.cell_size,
        }
    }

    pub fn cells(&self, grid_sizing: &GridSizing) -> GridIndex {
        match self {
            Size::Meters(v) => (v / grid_sizing.cell_size).round().as_grid_index(),
            Size::Cells(idx) => *idx,
        }
    }
}

/// Enum describing cells of a grid
#[derive(Clone, Debug)]
pub enum GridCells {
    /// Box-shaped region of entire grid (excluding boundary cells)
    Full,
    /// Box-shaped region of cells
    ///
    /// `start` and `end` are **inclusive**, so making them coplanar will make a one-cell-thick "box"
    /// shaped like a plane
    Box {
        start: Coordinates,
        end: Coordinates,
    },
    /// A hollow ellipsoid of grid cells—NOT a solid ellipsoid.
    Ellipsoid {
        /// Coordinates of ellipsoid center
        center: Coordinates,
        /// Radii (lengths of semi-axes) of ellipsoid
        radii: Size,
    },
    /// List of specific cells.
    Cells(Vec<Coordinates>),
}

impl GridCells {
    pub fn box_region(start: impl Into<Coordinates>, end: impl Into<Coordinates>) -> Self {
        let start = start.into();
        let end = end.into();
        Self::Box { start, end }
    }

    pub fn ellipsoid(center: impl Into<Coordinates>, radii: impl Into<Size>) -> Self {
        let center = center.into();
        let radii = radii.into();
        Self::Ellipsoid { center, radii }
    }

    pub fn compute_cell_idxs(&self, sizing: &GridSizing) -> TaserResult<Vec<Coordinates>> {
        // TODO: enable ndarray rayon feature
        match self {
            Self::Full => {
                let (start, end) = self.bounding_box(sizing);
                Self::box_region(start, end).compute_cell_idxs(sizing)
            }
            Self::Box { start, end } => {
                let start = start.cell_idx(sizing);
                let end = end.cell_idx(sizing);
                let n_cells3 = GridIndex::from_index_array(
                    SpatialAxis::ALL_SPATIAL.map(|a| start[a].abs_diff(end[a]) + 1)
                )
                    .n_cells_to_3d()
                    .as_usizevec3();
                Ok(
                    indices(Ix3(n_cells3.z, n_cells3.y, n_cells3.x))
                        .into_iter()
                        .map(|(z, y, x)| {
                            let idx3 = UVec3::new(x as _, y as _, z as _);
                            (start + GridIndex::from_uvec3(idx3)).into()
                        })
                        .collect::<Vec<_>>()
                )
            }
            &Self::Ellipsoid { center, radii } => {
                let r_offset = radii.cells(sizing).as_vect() + 0.5;
                let r_sq_inv = (r_offset * r_offset).recip();
                let centerf = center.cell_idx(sizing).as_vect();
                let (bb_min, bb_max) = self.bounding_box(sizing);
                let n_cells3 = (bb_max - bb_min + 1)
                    .n_cells_to_3d()
                    .as_usizevec3();
                indices(Ix3(n_cells3.z, n_cells3.y, n_cells3.x))
                    .into_iter()
                    .filter_map(|(z, y, x)| { // filter cells using ellipsoid equation
                        let cell_idx = bb_min + GridIndex::from_uvec3(
                            UVec3::new(x as _, y as _, z as _)
                        );
                        let diff = centerf - cell_idx.as_vect();
                        let is_inside = ((diff * diff) * r_sq_inv).element_sum() <= 1.;
                        // check for neighbors outside ellipsoid
                        let has_neighbor_outside = SpatialAxis::ALL_SPATIAL
                            .map(|axis| {
                                let incr = GridIndex::ZERO.with_axis(axis, 1);
                                let mut neighbor_idx3 = cell_idx + incr;
                                let mut diff = centerf - neighbor_idx3.as_vect();
                                let hi_is_outside = ((diff * diff) * r_sq_inv).element_sum() > 1.;
                                hi_is_outside || {
                                    neighbor_idx3 = cell_idx.saturating_sub(incr);
                                    diff = centerf - neighbor_idx3.as_vect();
                                    ((diff * diff) * r_sq_inv).element_sum() > 1.
                                }
                            })
                            .into_iter()
                            .any(|b| b);
                        (is_inside && has_neighbor_outside)
                            .then(|| {
                                GridError::inside_simulation_check(cell_idx, self, sizing)
                                    .map(|_| Coordinates::from(cell_idx))
                            })
                    })
                    .collect::<TaserResult<Vec<_>>>()
            }
            Self::Cells(cells) => Ok(cells.clone()),
        }
    }

    /// Computes `(min, max)` of a bounding box that encompasses all cells of `self`.
    ///
    /// `min` and `max` are **inclusive**
    pub fn bounding_box(&self, sizing: &GridSizing) -> (GridIndex, GridIndex) {
        match self {
            Self::Full => (GridIndex::ONE, sizing.n_cells - 2),
            Self::Box { start, end } => {
                let (min, max) = (start.cell_idx(sizing), end.cell_idx(sizing));
                (min.min(max), min.max(max))
            },
            Self::Ellipsoid { center, radii } => {
                let center = center.cell_idx(sizing);
                let half_extents = radii.cells(sizing) + 1; // 1 extra cell for spatial interpolation
                (center - half_extents, center + half_extents)
            }
            Self::Cells(cells) => {
                let iter = cells
                    .iter()
                    .map(|c| c.cell_idx(sizing));
                let min = iter
                    .clone()
                    .fold(GridIndex::ZERO, |min, idx| min.min(idx));
                let max = iter
                    .fold(GridIndex::ZERO, |max, idx| max.max(idx));
                (min, max)
            }
        }
    }

    /// Computes regions of a grid buffer that contain all grid cells as described in `self`.
    /// Regions may consist of other cells as well, since it speeds up readbacks that use this function
    /// for its inputs.
    ///
    /// Returned iterator yields `(offset, count)` items, where `offset` is the offset of grid buffer and
    /// `count` is the number of elements starting from that `offset`.
    pub fn compute_buffer_regions(&self, grid_sizing: &GridSizing) -> TaserResult<Vec<(usize, usize)>> {
        let n_cells = grid_sizing.n_cells;
        let buf_regions = match self {
            GridCells::Full => vec![(0, n_cells.element_product() as usize)],
            GridCells::Box { start, end } => {
                let pt1 = start.cell_idx(grid_sizing);
                let pt2 = end.cell_idx(grid_sizing);
                let start = pt1.min(pt2);
                let end = pt1.max(pt2);
                if end.cmpge(n_cells).any() {
                    Err(GridError::OutOfGrid {
                        cell_idx: end, grid_cells: self.clone(), n_cells
                    })?;
                }

                // TODO: optimization for regions spanning entire x-y dimensions of grid
                // one buffer copy for each x-row of cells (x rows are contiguous in memory)
                let dims = (end - start + 1).n_cells_to_3d().as_usizevec3();
                let start3 = start.cell_idx_to_3d();
                indices(Ix2(dims.z, dims.y))
                    .into_iter()
                    .map(|(z, y)| {
                        let z = z as Index;
                        let y = y as Index;
                        let buf_start = GridIndex::from_uvec3(start3 + UVec3::new(0, y, z))
                            .to_flat_idx(n_cells);
                        (buf_start as usize, dims.x)
                    })
                    .collect::<Vec<_>>()
            },
            GridCells::Ellipsoid { .. } => {
                // read back box region instead since that requires far less GPU commands
                let (start, end) = self.bounding_box(grid_sizing);
                Self::box_region(start, end).compute_buffer_regions(grid_sizing)?
            }
            GridCells::Cells(coords) => {
                // TODO: try sorting cell_idxs to reduce number of buffer copies?
                coords
                    .iter()
                    .copied()
                    .map(|c| {
                        let cell_idx = c.cell_idx(grid_sizing);
                        match cell_idx.cmplt(n_cells).all() {
                            true => Ok((cell_idx.to_flat_idx(n_cells) as usize, 1)),
                            false => Err(GridError::OutOfGrid {
                                cell_idx, grid_cells: self.clone(), n_cells
                            })?
                        }
                    })
                    .collect::<TaserResult<Vec<_>>>()?
            }
        };
        Ok(buf_regions)
    }
}

#[derive(thiserror::Error, Debug)]
pub enum GridError {
    #[error("GridCells extends outside grid:\n Cell {cell_idx} in GridCells: {grid_cells:?}\n Grid n_cells: {n_cells}")]
    OutOfGrid {
        cell_idx: GridIndex,
        grid_cells: GridCells,
        n_cells: GridIndex
    }
}

impl GridError {
    /// Checks if `cell_idx` from `cells` is inside the simulation. Returns `Ok(())` if it is inside,
    /// `Err(GridError)` otherwise.
    pub(crate) fn inside_simulation_check(cell_idx: GridIndex, cells: &GridCells, grid_sizing: &GridSizing) -> TaserResult<()> {
        grid_sizing.is_inside_simulation(cell_idx)
            .ok_or_else(|| {
                GridError::OutOfGrid {
                    cell_idx,
                    grid_cells: cells.clone(),
                    n_cells: grid_sizing.n_cells,
                }.into()
            })
    }
}