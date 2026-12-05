cfg_cpu! {
    use khal::ShaderArgsType;
}

use crate::math::*;
use crate::{cfg_cpu, en_spatial_avg_cmplx, h_spatial_avg_cmplx, workgroup_counts};
use bytemuck::{Pod, Zeroable};
use khal_std::index::MaybeIndexUnchecked;
use khal_std::macros::*;
use num_complex::Complex32;

/// DFT region shader supporting [`Box`](GpuDftRegionType::Box) and [`Cells`](GpuDftRegionType::Cells) region shapes.
///
/// # Dispatch Grid
/// Consists of a repeated sub-grid whose large enough for any DFT region to fit in. The sub grid is
/// repeated on the Z axis for each GPU DFT region.<br>
/// Regions without a box-like shape "fit" in this sub-grid if the number of cells it
/// has is `<=` the sub-grid's number of cells.
///
/// Z-dimension of the sub-grid is **always** a power of two, and the power is specified in [`GpuDftRegionsParams2`]
///
/// # Parameters
/// `dfts` consists of blocks of DFT vector fields and auxiliary DFT vectors that belong to a [`GpuDftRegion2`].
/// The vector fields are ordered as H, En, Sn, Auxiliary. Each vector field may or may not actually be stored
/// depending on [`GpuDftRegion2`]s' configurations. See the example:
/// ```
/// // region1 doesn't have H nor Sn field enabled, so they are excluded from the buffer.
/// //         |region0                                        <aux dfts for sn>  |region1 (just En fields)...
/// let dfts = [h01, h02, ..., en01, en02, ..., sn01, sn02,..., aux01, aux02, ..., en11, en12, ...];
/// ```
///
/// The `h` and `en` buffers are the entire H and En field from the FDTD simulation.
#[spirv_bindgen]
#[cfg_attr(feature = "dim1", spirv(compute(threads(1, 1, 64))))]
#[cfg_attr(feature = "dim2", spirv(compute(threads(8, 8, 1))))]
#[cfg_attr(feature = "dim3", spirv(compute(threads(4, 4, 4))))]
pub fn gpu_dft_regions_update2(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] grid: &GpuDftRegionsParams2,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] time_step: &u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] h: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] en: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] dft_regions: &[GpuDftRegion2],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] dfts: &mut [ComplexVec3],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] cell_flat_idxs: &[u32],
) {
    let region_idx = id.z >> grid.max_region_n_cells_z_exp;
    let cell_idx3_local = id.with_z(id.z - (1 << grid.max_region_n_cells_z_exp) * region_idx);
    let region = dft_regions.read(region_idx as usize);
    if cell_idx3_local.cmpge(region.n_cells3).any() { return; }

    let cell_flat_idx_local = GridIndex::from_uvec3(cell_idx3_local)
        .to_flat_idx(GridIndex::from_uvec3(region.n_cells3)) as usize;
    let cell_flat_idx = match region.region_type {
        GpuDftRegionType::Box => GridIndex::from_uvec3(region.min_cell_idx3 + cell_idx3_local)
            .to_flat_idx(GridIndex::from_uvec3(grid.n_cells3)) as usize,
        GpuDftRegionType::Cells =>
            cell_flat_idxs.read(region.cell_flat_idxs_start as usize + cell_flat_idx_local) as usize,
    };
    let k = region.kernel.powu(*time_step);
    let k_h = k * region.h_finalize_kernel;

    let mut h_dft = ComplexVec3::ZERO;
    let mut h_dft_idx = 0;
    if region.dft_fields.contains(DftFields::H) {
        h_dft_idx = region.h_dfts_start as usize + cell_flat_idx_local;
        h_dft = dfts.read(h_dft_idx) +
            ComplexVec3::from_real(h.read(cell_flat_idx).xyz()) * k_h;
        dfts.write(h_dft_idx, h_dft);
    }

    if !region.dft_fields.contains(DftFields::EN) { return; } // Sn needs En dft as well, so return here
    let en_dft_idx = region.en_dfts_start as usize + cell_flat_idx_local;
    let en_dft = dfts.read(en_dft_idx) + ComplexVec3::from_real(en.read(cell_flat_idx).xyz()) * k;
    dfts.write(en_dft_idx, en_dft);

    if !region.dft_fields.contains(DftFields::SN) { return; }
    // spatial averaging of En & H DFTs
    let grid_idx_incrs = UsizeVect3::from(grid.flat_idx_incrs);
    let mut en_neighbor_dft = ComplexVec3::ZERO;
    let mut h_neighbor_dft = ComplexVec3::ZERO;
    match region.region_type {
        GpuDftRegionType::Cells => {
            let aux_dft_idx = region.aux_dfts_start as usize + cell_flat_idx_local * GpuDftRegionType::NUM_AUX_DFTS_CELLS;
            h_neighbor_dft = dfts.read(aux_dft_idx) + ComplexVec3::new(
                h.at(cell_flat_idx + grid_idx_incrs.x).x * k_h,
                h.at(cell_flat_idx + grid_idx_incrs.y).y * k_h,
                h.at(cell_flat_idx + grid_idx_incrs.z).z * k_h
            );
            dfts.write(aux_dft_idx, h_neighbor_dft);
            en_neighbor_dft = dfts.read(aux_dft_idx + 1) + ComplexVec3::new(
                en.at(cell_flat_idx + grid_idx_incrs.y + grid_idx_incrs.z).x * k,
                en.at(cell_flat_idx + grid_idx_incrs.z + grid_idx_incrs.x).y * k,
                en.at(cell_flat_idx + grid_idx_incrs.x + grid_idx_incrs.y).z * k
            );
            dfts.write(aux_dft_idx + 1, en_neighbor_dft);
        }
        GpuDftRegionType::Box => {
            let local_idx_incrs = UsizeVect3::from(region.flat_idx_incrs);
            let aux_start = region.aux_dfts_start as usize;
            let at_max = cell_idx3_local.cmpeq(region.n_cells3 - 1);
            let cell_idx3_local = UsizeVect3::from(cell_idx3_local);
            let n_cells3 = UsizeVect3::from(region.n_cells3);

            // Notes:
            // There are `2 * (n_cells3.y * n_cells3.z) + (n_cells3.x * n_cells3.z) + (n_cells3.x * n_cells3.y)`
            //   aux dfts in total for Box regions.

            let mut aux_idx =
                if at_max.x { aux_start + (cell_idx3_local.z * n_cells3.y + cell_idx3_local.y) }
                else if at_max.y {
                    aux_start +
                        (n_cells3.y * n_cells3.z) +
                        (cell_idx3_local.z * n_cells3.x + cell_idx3_local.x)
                }
                else if at_max.z {
                    aux_start +
                        (n_cells3.y * n_cells3.z) + (n_cells3.x * n_cells3.z) +
                        (cell_idx3_local.y * n_cells3.x + cell_idx3_local.x)
                }
                else { usize::MAX }; // put invalid val if no aux dft is needed

            // Neighbor H DFT components
            // h x dft (+x neighbor)
            let dft_idx = if at_max.x { aux_idx } else { h_dft_idx + local_idx_incrs.x };
            let dft = dfts.at_mut(dft_idx);
            if at_max.x {
                // neighbor is outside bounds, so update aux dft
                // `dft` is set to be an aux dft if neighbor is out of bounds.
                dft.x += h.at(cell_flat_idx + grid_idx_incrs.x).x * k_h;
            }
            h_neighbor_dft.x = dft.x;
            // h y dft (+y neighbor)
            let dft_idx = if at_max.y { aux_idx } else { h_dft_idx + local_idx_incrs.y };
            let dft = dfts.at_mut(dft_idx);
            if at_max.y {
                dft.y += h.at(cell_flat_idx + grid_idx_incrs.y).y * k_h;
            }
            h_neighbor_dft.y = dft.y;
            // h z dft (+z neighbor)
            let dft_idx = if at_max.z { aux_idx } else { h_dft_idx + local_idx_incrs.z };
            let dft = dfts.at_mut(dft_idx);
            if at_max.z {
                dft.z += h.at(cell_flat_idx + grid_idx_incrs.z).z * k_h;
            }
            h_neighbor_dft.z = dft.z;

            // Neighbor En DFT components
            // increment aux_idx to skip h aux dfts
            aux_idx += (n_cells3.y * n_cells3.z) + (n_cells3.x * n_cells3.z) + (n_cells3.x * n_cells3.y);
            // en x dft (+yz neighbor)
            let dft_idx =
                if at_max.y || at_max.z { aux_idx }
                else { en_dft_idx + local_idx_incrs.y + local_idx_incrs.z };
            let dft = dfts.at_mut(dft_idx);
            if at_max.y || at_max.z {
                // neighbor is outside bounds, so update aux dft
                // `dft` is set to be an aux dft if neighbor is out of bounds.
                dft.x += en.at(cell_flat_idx + grid_idx_incrs.y + grid_idx_incrs.z).x * k;
            }
            en_neighbor_dft.x = dft.x;
            // en y dft (+xz neighbor)
            let dft_idx =
                if at_max.x || at_max.z { aux_idx }
                else { en_dft_idx + local_idx_incrs.x + local_idx_incrs.z };
            let dft = dfts.at_mut(dft_idx);
            if at_max.x || at_max.z {
                dft.y += en.at(cell_flat_idx + grid_idx_incrs.x + grid_idx_incrs.z).y * k;
            }
            en_neighbor_dft.y = dft.y;
            // en z dft (+xy neighbor)
            let dft_idx =
                if at_max.x || at_max.y { aux_idx }
                else { en_dft_idx + local_idx_incrs.x + local_idx_incrs.y };
            let dft = dfts.at_mut(dft_idx);
            if at_max.x || at_max.y {
                dft.z += en.at(cell_flat_idx + grid_idx_incrs.x + grid_idx_incrs.y).z * k;
            }
            en_neighbor_dft.z = dft.z;
        }
    };
    let en_m = (en_dft + en_neighbor_dft) * 0.5;
    let h_m = (h_dft + h_neighbor_dft) * 0.5;
    dfts.write(
        region.sn_dfts_start as usize + cell_flat_idx_local,
        en_m.cross(h_m.conj()) * 0.5
    );
}

#[cfg(not(target_arch_is_gpu))]
pub fn dft_regions_update_workgroups2(
    grid_n_cells: GridIndex,
    regions: &[GpuDftRegion2]
) -> (GpuDftRegionsParams2, [u32; 3]) {
    let n_cells3 = grid_n_cells.n_cells_to_3d();
    let flat_idx_incrs = UVec3::from_array(
        Axis::ALL_AXES.map(|a| {
            GridIndex::ZERO.with_axis(a, 1).to_flat_idx(grid_n_cells)
        })
    );
    let mut sub_grid_n_cells3 = regions
        .iter()
        .map(|r| r.n_cells3)
        .fold(UVec3::ONE, |max_n_cells3, n_cells3| n_cells3.max(max_n_cells3));
    let max_region_n_cells_z_exp = (sub_grid_n_cells3.z as Real).log2().ceil() as u32;
    sub_grid_n_cells3.z = 1 << max_region_n_cells_z_exp;
    let params = GpuDftRegionsParams2 {
        flat_idx_incrs,
        max_region_n_cells_z_exp,
        n_cells3,
        _padding0: 0,
    };

    let thread_count = sub_grid_n_cells3
        .with_z(sub_grid_n_cells3.z * regions.len() as u32)
        .to_array();
    (params, workgroup_counts!(thread_count, GpuDftRegionsUpdate2Args::WORKGROUP_SIZE))
}

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct GpuDftRegionsParams2 {
    /// Same as [`GridParameters.flat_idx_incrs`](crate::fdtd::GridParameters)
    pub flat_idx_incrs: UVec3,
    /// The repeated sub-grid within dispatch grid is a power of two, and this
    /// number stores which power that is.
    pub max_region_n_cells_z_exp: u32,
    /// Same as [`GridParameters.n_cells3`](crate::fdtd::GridParameters)
    pub n_cells3: UVec3,
    pub _padding0: u32,
}

/// One of these exist on the GPU for every frequency of the CPU-side DFT regions.
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct GpuDftRegion2 {
    /// The shape of this region
    pub region_type: GpuDftRegionType,
    pub dft_fields: DftFields,
    pub cell_count: u32,
    /// Offset of `cell_flat_idxs` where region's cell indices start.
    ///
    /// `cell_flat_idxs` buffer is made such that this value remains the same across all GPU DFT regions
    /// that come from the same CPU DFT region.
    pub cell_flat_idxs_start: u32,

    /// Size of pseudo-grid of cells this region consists of.
    ///
    /// For regions consisting of arbitrary cells, pseudo-grid is a cube grid with side lengths of
    /// `ceil(N.pow(1/3))`, where `N` is the total number of cells the region has.
    pub n_cells3: UVec3,
    pub _padding0: u32,
    pub flat_idx_incrs: UVec3,
    pub _padding1: u32,
    /// Smallest cell index within this region (not local to this region)
    pub min_cell_idx3: UVec3,
    pub _padding2: u32,

    pub h_dfts_start: u32,
    pub en_dfts_start: u32,
    pub sn_dfts_start: u32,
    /// Contains offset of the `dfts` buffer where extra DFTs are stored
    ///
    /// Used for computing Sn fields, which uses spatial averaging of DFTs
    pub aux_dfts_start: u32,

    /// `e^(-jw*dt)`
    pub kernel: Complex32,
    /// `(e^(-jw*dt)).sqrt()`
    pub h_finalize_kernel: Complex32,
}

/// Describes the shape of a [`GpuDftRegion2`]
#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(u32)]
pub enum GpuDftRegionType {
    /// Box-shaped region.
    ///
    /// Replaces `Full` region type since `Full` is just  a `Box` region with
    /// `GpuDftRegion.min_cell_idx3 == UVec3::ONE` and `n_cells3` set to the grid's
    /// dimensions minus `UVec3::splat(2)`.<br>
    /// Those values exclude the boundary cells. This ensures spatial averaging is possible at boundaries and
    /// accurate with boundary conditions.
    Box = 0,
    /// List of arbitrary cells
    Cells = 1,
}

impl GpuDftRegionType {
    pub const NUM_AUX_DFTS_CELLS: usize = 2;
}

// SAFETY: GpuDftRegionType has a zero variant.
unsafe impl Zeroable for GpuDftRegionType {}
// SAFETY: GpuDftRegionType has u32 representation, and u32 is also POD.
unsafe impl Pod for GpuDftRegionType {}

/// The dispatch grid is a collection of sub-grids that any DFT region could fit in, where the
/// sub grid is repeated on the Z axis for each GPU DFT region.
///
/// See [`GpuDftRegion`] for what it represents.
#[spirv_bindgen]
#[cfg_attr(feature = "dim1", spirv(compute(threads(1, 1, 64))))]
#[cfg_attr(feature = "dim2", spirv(compute(threads(8, 8, 1))))]
#[cfg_attr(feature = "dim3", spirv(compute(threads(4, 4, 4))))]
pub fn gpu_dft_regions_update(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] params: &GpuDftRegionsParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] time_step: &u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] h: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] en: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] regions: &[GpuDftRegion],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] h_dfts: &mut [ComplexVec3],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] en_dfts: &mut [ComplexVec3],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] sn_dfts: &mut [ComplexVec3],
) {
    let region_idx = id.z / params.max_region_n_cells.z;
    let region = regions.read(region_idx as usize);

    if region.fields.is_empty() { return; }

    let local_cell_idx = id.with_z(id.z - region_idx * params.max_region_n_cells.z);
    if local_cell_idx.cmpge(region.n_cells3).any() { return; }

    let idx_dft = (region.dfts_start_idx + grid_idx3_to_flat_idx(local_cell_idx, region.n_cells3)) as usize;
    let cell_idx = GridIndex::from_uvec3(region.cell_idx_min + local_cell_idx);
    let idx = cell_idx.to_flat_idx(GridIndex::from_uvec3(params.n_cells3)) as usize;

    let k = region.kernel.powu(*time_step);
    let h_dft = h_dfts.read(idx_dft) + k * region.h_finalize_k
        * ComplexVec3::from_real(h.read(idx).xyz());
    let en_dft = en_dfts.read(idx_dft) + k * ComplexVec3::from_real(en.read(idx).xyz());
    h_dfts.write(idx_dft, h_dft);
    en_dfts.write(idx_dft, en_dft);

    if !region.fields.contains(DftFields::SN) { return; }
    let en_m = en_spatial_avg_cmplx::<true>(en_dfts, en_dft, idx_dft, region.flat_idx_incrs, region.cell_count as _);
    let h_m = h_spatial_avg_cmplx::<true>(h_dfts, h_dft, idx_dft, region.flat_idx_incrs, region.cell_count as _);
    sn_dfts.write(idx_dft, en_m.cross(h_m.conj()) * 0.5);
}

cfg_cpu! {
    pub fn dft_regions_update_workgroups(regions_params: &GpuDftRegionsParams) -> [u32; 3] {
        let thread_count = regions_params.max_region_n_cells
            .with_z(regions_params.max_region_n_cells.z * regions_params.n_regions)
            .to_array();
        workgroup_counts!(thread_count, GpuDftRegionsUpdateArgs::WORKGROUP_SIZE)
    }
}

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct GpuDftRegionsParams {
    pub max_region_n_cells: UVec3,
    pub n_regions: u32,
    /// Same as [`GridParameters.n_cells3`](crate::fdtd::GridParameters)
    pub n_cells3: UVec3,
    /// Same as [`GridParameters.n_cells3`](crate::fdtd::GridParameters)
    pub dt: Real,
}

impl GpuDftRegionsParams {
    pub fn new(n_cells3: UVec3, dt: Real, dft_regions: &[GpuDftRegion]) -> Self {
        let mut max_region_n_cells = UVec3::MIN;
        for region in dft_regions {
            max_region_n_cells = max_region_n_cells.max(region.n_cells3);
        }
        Self {
            max_region_n_cells,
            n_regions: dft_regions.len() as u32,
            n_cells3,
            dt,
        }
    }
}

/// Represents GPU version of the CPU-side `DftRegion`, where one copy exists on the GPU for every
/// frequency of a `DftRegion`.
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct GpuDftRegion {
    pub cell_idx_min: UVec3,
    pub dfts_start_idx: u32,
    pub n_cells3: UVec3,
    pub freq: Real,
    pub flat_idx_incrs: UVec3,
    pub cell_count: u32,
    pub kernel: Complex32,
    pub h_finalize_k: Complex32,
    pub fields: DftFields,
    pub _padding0: [u32; 3],
}

bitflags::bitflags! {
    #[derive(Copy, Clone, Pod, Zeroable, Default, Debug)]
    #[repr(C)]
    pub struct DftFields: u32 {
        const H = 1 << 0;
        // TODO: const DN = 1 << 1;
        //       don't forget to update DftFields functions after adding these, if necessary
        const EN = 1 << 2;
        const SN = Self::H.bits() | Self::EN.bits() | (1 << 3);
    }
}

impl DftFields {
    #[inline]
    pub fn enabled(&self) -> bool {
        self.intersects(Self::H | Self::EN)
    }
}
