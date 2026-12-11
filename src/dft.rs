use crate::gpu_util::*;
use crate::prelude::*;
use khal::backend::{Backend, Buffer, DispatchGrid, GpuBackend, GpuBuffer, GpuPass, GpuReadback};
use ndarray::Ix3;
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
    dfts: Vec<ComplexVec3>,
    dfts_read: GpuReadback<ComplexVec3>,
}

macro_rules! readback_get {
    ($name:ident, $field_flag:expr, $field_str:expr, $field_start:ident) => {
        /// Gets the raw field DFT data as a 3D array
        pub fn $name(&self, region: &Arc<DftRegion>, freq_idx: usize, state: &DftRegionStates) -> TaserResult<ndarray::Array3<ComplexVec3>> {
            let gpu_region = state
                .region_data
                .iter()
                .find_map(|data| {
                    data
                        .gpu_structs
                        .get(freq_idx)
                        .filter(|r| Arc::ptr_eq(&data.ptr, region) && r.dft_fields.contains($field_flag))
                })
                .ok_or_else(|| DftError::CannotFindVectorDFT($field_str, region.clone(), freq_idx))?;

            let idx_range = gpu_region.$field_start as usize..(gpu_region.$field_start + gpu_region.cell_count) as usize;
            let dims = match gpu_region.region_type {
                GpuDftRegionType::Box => gpu_region.n_cells3.as_usizevec3(),
                GpuDftRegionType::Cells => USizeVec3::new(gpu_region.cell_count as usize, 1, 1),
            };

            let field = self.dfts.get(idx_range).expect("region offsets were calculated properly");
            Ok(ndarray::Array3::from_shape_vec(Ix3(dims.z, dims.y, dims.x), field.to_vec())
                    .expect("region cell counts were calculated properly"))
        }
    };
}

impl DftRegionReadback {
    pub fn new(backend: &GpuBackend, state: &DftRegionStates) -> TaserResult<Self> {
        Ok(Self {
            dfts: vec![ComplexVec3::ZERO; state.dfts.len()],
            dfts_read: GpuReadback::new(backend, state.dfts.len())?,
        })
    }

    readback_get!(get_h, DftFields::H, "H", h_dfts_start);
    readback_get!(get_en, DftFields::EN, "En", en_dfts_start);
    readback_get!(get_sn, DftFields::SN, "Sn", sn_dfts_start);

    // r is radius
    // theta - angle from +z towards +xy plane quadrant (0 to pi)
    // phi - azimuthal angle from +x on x-y plane (0 to 2pi)
    pub fn try_get_spherical(
        state: &DftRegionStates,
        region: &Arc<DftRegion>,
        r: Real,
        theta: Real,
        phi: Real
    ) -> TaserResult<ComplexVec3> {
        todo!("either implement this, or make structs for each kind of region that have special readback fns")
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
        self.dfts_read.try_take(backend, &mut self.dfts)
    }

    pub fn request_copy(&mut self, backend: &GpuBackend, state: &DftRegionStates) -> TaserResult<()> {
        if self.dfts_read.is_idle() {
            self.dfts_read.request_copy(backend, &state.dfts, 0)?;
        }
        Ok(())
    }
}

pub struct DftRegionStates {
    region_data: Vec<DftRegionGpuData>,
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
        let mut create_structs = |region: &Arc<DftRegion>, vfield_dft_count: u32, aux_dft_count: u32, uninit: GpuDftRegion| {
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
        let mut cells_fn = |region: &Arc<DftRegion>, cell_idxs: &Vec<Coordinates>| -> TaserResult<_> {
            let idxs = cell_idxs
                .iter()
                .map(|c| {
                    let idx = c.cell_idx(grid_sizing);
                    GridError::inside_simulation_check(idx, &region.cells, grid_sizing)
                        .map(|_| idx.to_flat_idx(grid_sizing.n_cells))
                })
                .collect::<TaserResult<Vec<_>>>()?;
            let vfield_dft_count = cell_idxs.len() as Index;
            let aux_dft_count = vfield_dft_count * GpuDftRegionType::NUM_AUX_DFTS_CELLS as Index;
            let uninit = GpuDftRegion {
                region_type: GpuDftRegionType::Cells,
                dft_fields: region.fields,
                cell_count: cell_idxs.len() as u32,
                cell_flat_idxs_start: cell_flat_idxs_len,
                n_cells3: GridIndex::splat((cell_idxs.len() as Real).cbrt().ceil() as Index)
                    .n_cells_to_3d(),
                ..GpuDftRegion::INVALID
            };
            cell_flat_idxs_len += cell_idxs.len() as u32;
            Ok((vfield_dft_count, aux_dft_count, uninit, Some(idxs)))
        };
        let region_data = region_objs
            .iter()
            .map(|region| {
                let desc = DftRegionDescription::new(region, grid_sizing)?;
                let (gpu_structs, cell_flat_idxs) = match &desc {
                    &DftRegionDescription::Box { n_cells3, min_cell_idx3, fields, cell_count } => {
                        let vfield_dft_count = n_cells3.element_product();
                        let aux_dft_count = 2 *
                            ((n_cells3.y * n_cells3.z) + (n_cells3.x * n_cells3.z) + (n_cells3.x * n_cells3.y));
                        let uninit_struct = GpuDftRegion {
                            region_type: GpuDftRegionType::Box,
                            dft_fields: region.fields,
                            cell_count: n_cells3.element_product(),
                            n_cells3,
                            flat_idx_incrs: GridIndex::flat_idx_incrs(GridIndex::from_uvec3(n_cells3)),
                            min_cell_idx3,
                            ..GpuDftRegion::INVALID
                        };
                        (create_structs(region, vfield_dft_count, aux_dft_count, uninit_struct), None)
                    }
                    DftRegionDescription::Ellipsoid { cell_idxs, .. } => {
                        // same as Cells when in GPU
                        let (vfield_dft_count, aux_dft_count, uninit, idxs) =
                            cells_fn(region, cell_idxs)?;
                        (create_structs(region, vfield_dft_count, aux_dft_count, uninit), idxs)
                    },
                    DftRegionDescription::Cells { .. } => {
                        let GridCells::Cells(cell_idxs) = &region.cells else { unreachable!() };
                        let (vfield_dft_count, aux_dft_count, uninit, idxs) =
                            cells_fn(region, cell_idxs)?;
                        (create_structs(region, vfield_dft_count, aux_dft_count, uninit), idxs)
                    }
                };
                Ok(DftRegionGpuData { ptr: region.clone(), desc, gpu_structs, cell_flat_idxs })
            })
            .collect::<TaserResult<Vec<_>>>()?;

        let dft_regions = region_data
            .iter()
            .map(|desc| desc.gpu_structs.iter().copied())
            .flatten()
            .collect::<Vec<_>>();
        let mut cell_flat_idxs = region_data
            .iter()
            .map(|data| data.cell_flat_idxs.clone().unwrap_or(vec![]))
            .flatten()
            .collect::<Vec<_>>();
        if cell_flat_idxs.is_empty() { cell_flat_idxs.push(u32::MAX) }

        let (params, update_workgroups) =
            dft_regions_update_workgroups(args.grid_sizing.n_cells, &dft_regions);
        Ok(Self {
            region_data,
            params: params.create_gpu_uniform(backend)?,
            dft_regions: dft_regions.create_gpu_buffer(backend)?,
            dfts: vec![ComplexVec3::ZERO; dfts_len as usize].create_gpu_buffer(backend)?,
            cell_flat_idxs: cell_flat_idxs.create_gpu_buffer(backend)?,
            update_workgroups,
        })
    }

    pub fn regions(&self) -> &GpuBuffer<GpuDftRegion> { &self.dft_regions }
    pub fn dfts(&self) -> &GpuBuffer<ComplexVec3> { &self.dfts }
    pub fn all_region_data(&self) -> &[DftRegionGpuData] { &self.region_data }

    pub fn get_region_desc(&self, region: &Arc<DftRegion>) -> TaserResult<&DftRegionDescription> {
        self.region_data.iter()
            .find_map(|v| Arc::ptr_eq(&v.ptr, region).then_some(&v.desc))
            .ok_or_else(|| DftError::CannotFindRegion(region.clone()).into())
    }
}

#[derive(Clone)]
pub struct DftRegionGpuData {
    pub ptr: Arc<DftRegion>,
    pub desc: DftRegionDescription,
    pub(crate) gpu_structs: Vec<GpuDftRegion>,
    pub(crate) cell_flat_idxs: Option<Vec<u32>>,
}

impl DftRegionGpuData {
    pub fn gpu_structs(&self) -> &[GpuDftRegion] { &self.gpu_structs }
    pub fn cell_flat_idxs(&self) -> Option<&[u32]> { self.cell_flat_idxs.as_ref().map(Vec::as_slice) }
}

#[derive(Clone, Debug)]
pub enum DftRegionDescription {
    Box {
        n_cells3: UVec3,
        min_cell_idx3: UVec3,
        fields: DftFields,
        cell_count: usize,
    },
    Ellipsoid {
        center: GridIndex,
        radii: GridIndex,
        cell_idxs: Vec<Coordinates>,
    },
    Cells {
        fields: DftFields,
    }
}

impl DftRegionDescription {
    pub fn new(region: &Arc<DftRegion>, grid_sizing: &GridSizing) -> TaserResult<Self> {
        let box_region = || -> TaserResult<_> {
            let (min, max) = region.cells.bounding_box(grid_sizing);
            GridError::inside_simulation_check(min, &region.cells, grid_sizing)?;
            GridError::inside_simulation_check(max, &region.cells, grid_sizing)?;
            let r_n_cells = (max - min) + 1;
            let r_n_cells3 = r_n_cells.n_cells_to_3d();
            Ok(Self::Box {
                n_cells3: r_n_cells3,
                min_cell_idx3: min.cell_idx_to_3d(),
                fields: region.fields,
                cell_count: r_n_cells.element_product() as _,
            })
        };

        let selff = match &region.cells {
            GridCells::Full | GridCells::Box { .. } => box_region()?,
            GridCells::Ellipsoid { center, radii } => {
                Self::Ellipsoid {
                    center: center.cell_idx(grid_sizing),
                    radii: radii.cells(grid_sizing),
                    cell_idxs: region.cells.compute_cell_idxs(grid_sizing)?,
                }
            }
            GridCells::Cells(..) => Self::Cells { fields: region.fields },
        };
        Ok(selff)
    }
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
    #[error("Couldn't find {0} vector field DFT in region {1:?} with frequency idx {2}")]
    CannotFindVectorDFT(&'static str, Arc<DftRegion>, usize),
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