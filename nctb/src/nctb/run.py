'''
Open dask cluster and run routine
'''

from nctb.io import CESM2VarEns, CESM2Var, FileGroupInput, FileInput, ScenarioPath
from nctb.save import save_nc

from itertools import chain, islice
from functools import partial
import logging
from typing import Union

from dask.distributed import Client
import dask
import xarray as xr


def get_shared_scenarios(fgs: FileGroupInput):
    fgs = iter(fgs)
    shared_scenarios = set(next(fgs).keys())
    for fg in fgs:
        scenarios = set(fg.keys())
        shared_scenarios &= scenarios
    return shared_scenarios


def load_data(fi: Union[FileGroupInput, FileInput]):
    return fi.load_data()


def run(
    op,
    func, 
    output_dir, output_variable, 
    input_ens, input_sce=[], input_all=[], 
    scenarios=None, N_ensembles=None,
    chunk_time=True, compress=False,
    dry_run=False,
    run_once=False,
    run_N=None,
    return_delayed=False,
    client: Client =None
):
    input_ens_fgs = [CESM2VarEns(d).filegroup for d in input_ens]
    input_sce_fgs = [CESM2Var(d).filegroup for d in input_sce]
    dss_all = [xr.open_dataset(fp) for fp in input_all]

    shared_scenarios = get_shared_scenarios(chain(input_ens_fgs, input_sce_fgs))

    if scenarios is not None:
        missing_scenarios = set(scenarios) - shared_scenarios
        if len(missing_scenarios) > 0:
            raise ValueError(f'missing scenarios {missing_scenarios}')
        
        shared_scenarios = scenarios
    else:
        shared_scenarios = sorted(shared_scenarios)
    logging.info(f'Scenarios to process: {shared_scenarios}')

    def save_func(ds, fp):
        return save_nc(
            ds, fp, 
            chunk_time=chunk_time,
            compress=compress
        )

    if op == 'map':
        create_delayed = create_delayed_map
    elif op == 'reduce':
        create_delayed = create_delayed_reduce
    else:
        raise ValueError(f'Invalid op={op}')
    
    to_compute = create_delayed(
        func, save_func, 
        input_ens_fgs, input_sce_fgs, dss_all, 
        shared_scenarios,
        output_dir, output_variable,
        N_ensembles=N_ensembles
    )
    logging.debug(f'to_compute: {to_compute}')

    if dry_run:
        for delayed, params in to_compute.items():
            print(delayed, *params)
    elif return_delayed:
        return to_compute
    else:
        if run_once:
            to_run = [next(iter(to_compute.keys()))]
        elif run_N is not None:
            to_run = list(islice(iter(to_compute.keys()), run_N))
        else:
            to_run = list(to_compute.keys())
        
        if client is None:
            dask.compute(*to_run)
        else:
            return client.compute(to_run)


run_map = partial(run, 'map')
run_reduce = partial(run, 'reduce')


def create_delayed_map(
    func, save_func,
    input_ens_fgs: list[FileGroupInput], 
    input_sce_fgs: list[FileGroupInput], 
    dss_all: list[xr.Dataset],
    shared_scenarios,
    output_dir, output_variable,
    N_ensembles=None
):
    to_compute = {}

    for scenario in shared_scenarios:
        dss_sce = [load_data(fg[scenario]) for fg in input_sce_fgs]
        fgs_sce = [fg[scenario] for fg in input_ens_fgs]
        logging.debug(f'total of {len(dss_sce)} scenario datasets')

        ensembles = fgs_sce[0].keys()
        logging.debug(f'found ensembles: {ensembles}')
        for ensemble in ensembles[:N_ensembles]:
            fgs_sce_ens = [fg[ensemble] for fg in fgs_sce]
            dss_ens = [load_data(fi) for fi in fgs_sce_ens]
            logging.debug(f'loaded ensemble data (len={len(dss_ens)})')

            ctx = {
                'scenario': scenario,
                'ensemble': ensemble
            }
            ds_out = func(*dss_ens, *dss_sce, *dss_all, ctx=ctx)
            s = (f'{list(ds.keys())}: {dict(ds.sizes)}' for ds in chain(dss_ens, dss_sce, dss_all))
            logging.debug(f'called with {", ".join(s)}')

            fp_out = fgs_sce_ens[0].template_fp(output_dir, output_variable)
            ds_delayed = save_func(ds_out, fp_out)
            
            to_compute[ds_delayed] = (scenario, ensemble, fp_out)
    
    return to_compute


def create_delayed_reduce(
    func, save_func,
    input_ens_fgs: list[FileGroupInput], 
    input_sce_fgs: list[FileGroupInput], 
    dss_all: list[xr.Dataset],
    shared_scenarios, 
    output_dir, output_variable,
    N_ensembles=None
):
    to_compute = {}

    for scenario in shared_scenarios:
        fgs_ens = [fg[scenario] for fg in input_ens_fgs]
        dss_ens = [load_data(fg) for fg in fgs_ens]
        ensembles = fgs_ens[0].keys()
        logging.debug(f'found ensembles: {ensembles}')

        dss_sce = [load_data(fg[scenario]) for fg in input_sce_fgs]
        logging.debug(f'total of {len(dss_sce)} scenario datasets')

        ctx = {
            'scenario': scenario,
        }
        ds_out = func(*dss_ens, *dss_sce, *dss_all, ctx=ctx)

        fp_out = ScenarioPath.from_parts(output_dir, scenario, output_variable)
        ds_delayed = save_func(ds_out, fp_out)
        
        to_compute[ds_delayed] = (scenario, fp_out)
    
    return to_compute