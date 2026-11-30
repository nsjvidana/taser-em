cfg_cpu! {
    use khal::ShaderArgsType;
}

use crate::math::*;
use crate::{cfg_cpu, en_spatial_avg_cmplx, h_spatial_avg_cmplx, workgroup_counts};
use bytemuck::{Pod, Zeroable};
use khal_std::index::MaybeIndexUnchecked;
use khal_std::macros::*;
use num_complex::Complex32;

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
