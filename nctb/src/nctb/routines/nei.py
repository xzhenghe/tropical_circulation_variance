import xarray as xr


def calc_NEI_components(
    LHFLX, SHFLX, FLNS, FLNT, FSNT, FSNS,
    LW_atm_name='LW_atm', SW_atm_name='SW_atm', LHSH_name='LHSH',
    LHSHpsfc_name='LHSHpsfc', LWSW_toa_name='LWSW_toa', 
    NEI_name='NEI'
):
    LW_atm = FLNS - FLNT
    SW_atm = FSNT - FSNS
    LHSH = LHFLX + SHFLX

    LHSHpsfc = LHSH + FLNS - FSNS
    LWSW_toa = FSNT - FLNT

    NEI = LHSH + LW_atm + SW_atm

    LW_atm.name = LW_atm_name
    SW_atm.name = SW_atm_name
    LHSH.name = LHSH_name
    LHSHpsfc.name = LHSHpsfc_name
    LWSW_toa.name = LWSW_toa_name
    NEI.name = NEI_name

    ds = xr.Dataset({
        LW_atm_name: LW_atm,
        SW_atm_name: SW_atm,
        LHSH_name: LHSH,
        LHSHpsfc_name: LHSHpsfc,
        LWSW_toa_name: LWSW_toa,
        NEI_name: NEI,
    })
    return ds