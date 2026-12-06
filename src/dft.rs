use crate::gpu_util::*;
use crate::prelude::*;
use itertools::Itertools;
use khal::backend::{Backend, Buffer, DispatchGrid, GpuBackend, GpuBuffer, GpuPass, GpuReadback};
use ndarray::IxDyn;
use parry3d::bounding_volume::Aabb;
use std::sync::Arc;
use taser_em_shaders::dft::*;
use taser_em_shaders::math::*;

#[derive(Clone, Debug)]
pub struct DftRegion {
    pub frequencies: Vec<Real>,
    /// The grid cells this DFT region will run a DFT on.
    pub cells: GridCells,
    pub fields: DftFields,
}

impl DftRegion {
    pub fn new(frequencies: Vec<Real>, cells: GridCells, fields: DftFields) -> DftRegion {
        Self { frequencies, cells, fields }
    }
}

pub struct DftRegionsHook {
    update: GpuDftRegionsUpdate,
}

impl DftRegionsHook {
    pub fn new(backend: &GpuBackend) -> TaserResult<Self> {
        Ok(Self {
            update: GpuDftRegionsUpdate::from_dir(backend, &crate::SPIRV_DIR)?,
        })
    }
}

impl FdtdLossyHook for DftRegionsHook {
    type StateType = DftRegionStates;

    fn dispatch_step<BC: BoundaryConditionTypes>(
        &self,
        pass: &mut GpuPass,
        sim_state: &mut FdtdLossyState<BC>,
        state: &mut Self::StateType,
    ) -> TaserResult<()> {
        let DftRegionStates {
            params, dft_regions: regions,
            dfts, cell_flat_idxs,
            update_workgroups, ..
        } = state;

        // TODO: defer this shader by cloning En & H into separate buffer
        self.update.call(
            pass,
            DispatchGrid::Grid(*update_workgroups),
            params,
            &sim_state.t_idx,
            &sim_state.h,
            &sim_state.en,
            regions,
            dfts,
            cell_flat_idxs
        )?;
        Ok(())
    }
}

pub struct DftRegionReadback {
    refs: Vec<DftRegionDescription>,
    h_dfts: Vec<ComplexVec3>,
    en_dfts: Vec<ComplexVec3>,
    sn_dfts: Vec<ComplexVec3>,
    h_dfts_read: GpuReadback<ComplexVec3>,
    en_dfts_read: GpuReadback<ComplexVec3>,
    sn_dfts_read: GpuReadback<ComplexVec3>,
}

macro_rules! readback_get {
    ($name:ident, $field:ident) => {
        pub fn $name(&self, region: &Arc<DftRegion>, freq_idx: usize) -> TaserResult<ndarray::ArrayD<ComplexVec3>> {
            let desc = self.get_region_desc(region)?;
            let idx_range = {
                let start = desc.freq_buf_offset(freq_idx);
                start..(start + desc.cell_count as usize)
            };
            let field = self.$field.get(idx_range).expect("freq_idx must be a valid frequency index");
            let dims = desc.n_cells3.as_usizevec3().to_array();
            Ok(ndarray::ArrayD::from_shape_vec(IxDyn(&dims), field.to_vec())
                    .expect("regions were initialized properly"))
        }
    };
}

impl DftRegionReadback {
    pub fn new(backend: &GpuBackend, state: &DftRegionStates) -> TaserResult<Self> {
        Ok(Self {
            refs: state.region_descs.clone(),
            h_dfts: vec![ComplexVec3::ZERO; state.h_dfts.len()],
            en_dfts: vec![ComplexVec3::ZERO; state.en_dfts.len()],
            sn_dfts: vec![ComplexVec3::ZERO; state.sn_dfts.len()],
            h_dfts_read: GpuReadback::new(backend, state.h_dfts.len())?,
            en_dfts_read: GpuReadback::new(backend, state.en_dfts.len())?,
            sn_dfts_read: GpuReadback::new(backend, state.sn_dfts.len())?,
        })
    }

    readback_get!(get_h, h_dfts);
    readback_get!(get_en, en_dfts);
    readback_get!(get_sn, sn_dfts);

    pub fn get_region_desc(&self, region: &Arc<DftRegion>) -> TaserResult<&DftRegionDescription> {
        self.refs.iter()
            .find(|r| Arc::ptr_eq(&r.ptr, region))
            .ok_or(DftError::CannotFindRegion(region.clone()).into())
    }

    pub fn sync(&mut self, backend: &GpuBackend, state: &DftRegionStates) -> TaserResult<()> {
        self.read_back(backend)?;
        self.request_copy(backend, state)
    }

    pub fn read_back(&mut self, backend: &GpuBackend) -> TaserResult<()> {
        backend.synchronize()?;
        self.try_read_back(backend);
        Ok(())
    }

    pub fn try_read_back(&mut self, backend: &GpuBackend) -> bool {
        self.h_dfts_read.try_take(backend, &mut self.h_dfts) &&
            self.en_dfts_read.try_take(backend, &mut self.en_dfts) &&
            self.sn_dfts_read.try_take(backend, &mut self.sn_dfts)
    }

    pub fn request_copy(&mut self, backend: &GpuBackend, state: &DftRegionStates) -> TaserResult<()> {
        if self.h_dfts_read.is_idle() {
            self.h_dfts_read.request_copy(backend, &state.h_dfts, 0)?;
        }
        if self.en_dfts_read.is_idle() {
            self.en_dfts_read.request_copy(backend, &state.en_dfts, 0)?;
        }
        if self.sn_dfts_read.is_idle() {
            self.sn_dfts_read.request_copy(backend, &state.sn_dfts, 0)?;
        }
        Ok(())
    }
}

pub struct DftRegionStates {
    region_descs: Vec<DftRegionDescription>,
    params: GpuBuffer<GpuDftRegionsParams>,
    dft_regions: GpuBuffer<GpuDftRegion>,
    dfts: GpuBuffer<ComplexVec3>,
    cell_flat_idxs: GpuBuffer<u32>,
    update_workgroups: [u32; 3],
}

impl DftRegionStates {
    pub fn new(backend: &GpuBackend, args: StateConstructionArgs, region_objs: &[Arc<DftRegion>]) -> TaserResult<Self> {
        if region_objs.is_empty() { return Err(DftError::NoRegions.into()) }

        let dt = args.simulation.fdtd_parameters.dt;
        let grid_sizing = &args.grid_sizing;
        let cell_idx_last = grid_sizing.n_cells - 1;
        let grid_extents_world = Aabb::new(
            Coordinates::CellIndex(GridIndex::ZERO).world_pos(grid_sizing).to_3d(Vec3::ZERO),
            Coordinates::CellIndex(grid_sizing.n_cells).world_pos(grid_sizing).to_3d(Vec3::ZERO)
        );

        let mut dfts_len = 0;
        let mut cell_flat_idxs_len = 0;
        // creates GpuDftRegion structs for each frequency
        let create_structs = |region: &Arc<DftRegion>, vfield_dft_count: u32, aux_dft_count: u32, uninit: GpuDftRegion| {
            region
                .frequencies
                .iter()
                .copied()
                .map(|freq| {
                    let h_dfts_start = dfts_len;
                    if region.fields.contains(DftFields::H) { dfts_len += vfield_dft_count; }
                    let en_dfts_start = dfts_len;
                    if region.fields.contains(DftFields::EN) { dfts_len += vfield_dft_count; }
                    let sn_dfts_start = dfts_len;
                    if region.fields.contains(DftFields::SN) { dfts_len += vfield_dft_count; }
                    let aux_dfts_start = dfts_len;
                    dfts_len += aux_dft_count;
                    GpuDftRegion {
                        h_dfts_start,
                        en_dfts_start,
                        sn_dfts_start,
                        aux_dfts_start,
                        kernel: Complex32::from_polar(1., -core::f32::consts::TAU * freq * dt),
                        h_finalize_kernel: Complex32::from_polar(1., -core::f32::consts::TAU * freq * 0.5 * dt),
                        ..uninit
                    }
                })
                .collect::<Vec<_>>()
        };
        // creates GpuDftRegion structs for box-shaped regions
        let box_region_fn = |region: &Arc<DftRegion>, start: Coordinates, end: Coordinates| {
            let idx1 = start.cell_idx(grid_sizing);
            let idx2 = end.cell_idx(grid_sizing);
            let min = idx1.min(idx2);
            let max = idx1.max(idx2);
            if min.cmplt(GridIndex::ONE).any() || max.cmpge(cell_idx_last).any() {
                return Err(DftError::OutOfBoundsRegion { region: region.clone(), grid_extents_world });
            }

            let r_n_cells = (max - min) + 1;
            let r_n_cells3 = r_n_cells.n_cells_to_3d();
            let vfield_dft_count = r_n_cells3.element_product();
            let aux_dft_count = 2 * (r_n_cells3.y * r_n_cells3.z) +
                (r_n_cells3.x * r_n_cells3.z) + (r_n_cells3.x * r_n_cells3.y);
            let uninit = GpuDftRegion {
                region_type: GpuDftRegionType::Box,
                cell_count: r_n_cells3.element_product(),
                n_cells3: r_n_cells3,
                flat_idx_incrs: UVec3::from_array(Axis::ALL_AXES.map(|a| {
                    GridIndex::ZERO.with_axis(a, 1).to_flat_idx(r_n_cells)
                })),
                min_cell_idx3: min.cell_idx_to_3d(),
                ..GpuDftRegion::INVALID
            };
            let structs = create_structs(region, vfield_dft_count, aux_dft_count, uninit);
            Ok((structs, None))
        };
        let region_descs = region_objs
            .iter()
            .map(|region| {
                let (gpu_structs, cell_flat_idxs) = match &region.cells {
                    GridCells::Region { start, end } => box_region_fn(region, *start, *end)?,
                    GridCells::Cells(cells) => {
                        let idxs = cells
                            .iter()
                            .map(|c| {
                                let idx = c.cell_idx(grid_sizing);
                                (idx.cmpgt(GridIndex::ZERO).all() && idx.cmplt(cell_idx_last).all())
                                    .then_some(idx)
                                    .ok_or_else(|| DftError::OutOfBoundsRegion {
                                        region: region.clone(),
                                        grid_extents_world
                                    }.into())
                            })
                            .collect::<TaserResult<Vec<_>>>()?;

                        let vfield_dft_count = cells.len();
                        let aux_dft_count = vfield_dft_count * GpuDftRegionType::NUM_AUX_DFTS_CELLS;
                        let uninit = GpuDftRegion {
                            region_type: GpuDftRegionType::Cells,
                            dft_fields: region.fields,
                            cell_count: cells.len() as u32,
                            cell_flat_idxs_start: cell_flat_idxs_len,
                            n_cells3: GridIndex::splat((cells.len() as Real).cbrt().ceil() as Index)
                                .n_cells_to_3d(),
                            ..GpuDftRegion::INVALID
                        };
                        cell_flat_idxs_len += cells.len() as u32;
                        let structs = create_structs(region, vfield_dft_count as u32, aux_dft_count as u32, uninit);
                        (structs, Some(idxs))
                    },
                    GridCells::Full => {
                        let start = Coordinates::CellIndex(GridIndex::ONE);
                        let end = Coordinates::CellIndex(cell_idx_last - 1);
                        box_region_fn(region, start, end)?
                    },
                };
                Ok(DftRegionDescription {ptr: region.clone(), gpu_structs, cell_flat_idxs })
            })
            .collect::<TaserResult<Vec<_>>>()?;

        let dft_regions = region_descs
            .iter()
            .map(|desc| desc.gpu_structs.iter().copied())
            .flatten()
            .collect::<Vec<_>>();
        let cell_flat_idxs = region_descs
            .iter()
            .map(|desc| desc.cell_flat_idxs.unwrap_or(vec![]).iter().copied())
            .flatten()
            .collect::<Vec<_>>();

        let (params, update_workgroups) =
            dft_regions_update_workgroups(args.grid_sizing.n_cells, &dft_regions);
        Ok(Self {
            region_descs,
            params: params.create_gpu_uniform(backend)?,
            dft_regions: dft_regions.create_gpu_buffer(backend)?,
            dfts: vec![ComplexVec3::ZERO; dfts_len as usize].create_gpu_buffer(backend)?,
            cell_flat_idxs: cell_flat_idxs.create_gpu_buffer(backend)?,
            update_workgroups,
        })
    }

    pub fn regions(&self) -> &GpuBuffer<GpuDftRegion> { &self.dft_regions }

    pub fn get_region_desc(&self, region: &Arc<DftRegion>) -> Option<&DftRegionDescription> {
        self.region_descs.iter()
            .find(|v| Arc::ptr_eq(&v.ptr, region))
    }
}

#[derive(Clone)]
pub struct DftRegionDescription {
    pub ptr: Arc<DftRegion>,
    pub gpu_structs: Vec<GpuDftRegion>,
    pub cell_flat_idxs: Option<Vec<u32>>,
}

/// Helper function for creating a list of frequencies for a DFT.
///
/// # Arguments
/// - `range` - range of frequencies to resolve.
/// - `resolution` - splits `range` by this resolution such that the output [`Vec`] will have
///   `resolution + 1` elements.
pub fn frequencies_from_range(range: core::ops::RangeInclusive<Real>, resolution: usize) -> Vec<Real> {
    let mut frequencies = vec![0.; resolution + 1];
    let df = (range.end() - range.start()) / resolution as Real;
    for (i, f) in frequencies.iter_mut().enumerate() {
        *f = range.start() + df * i as Real;
    }
    frequencies
}

#[derive(thiserror::Error, Debug)]
pub enum DftError {
    #[error("Expected at least one frequency in DFT but none were provided")]
    NoFrequencies,
    #[error("Expected at least one DFT")]
    NoDfts,
    #[error("Couldn't find DFT function")]
    CannotFindFunction,
    #[error("At least one DFT region must be provided")]
    NoRegions,
    #[error("Couldn't find DFT region {0:?}")]
    CannotFindRegion(Arc<DftRegion>),
    #[error("Part of DFT region is outside simulation grid. Make sure regions don't intersect or pass boundary cells.\n\
        Region: {region:?}, Grid extents (world-space): {grid_extents_world:?}"
    )]
    OutOfBoundsRegion {
        region: Arc<DftRegion>,
        grid_extents_world: Aabb,
    },
    #[error("DFT region has zero thickness: {0:?}")]
    InvalidRegionSize(Arc<DftRegion>),
}