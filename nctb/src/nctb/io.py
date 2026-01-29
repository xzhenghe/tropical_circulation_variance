from typing import Union
from collections import defaultdict, namedtuple
from pathlib import Path
import math

import xarray as xr


def _get_date_range(dates):
    dates = sorted(dates)
    start = dates[0].split('-')[0]
    end = dates[-1].split('-')[1]
    return f'{start}-{end}'


def _get_biggest_var(ds: xr.Dataset):
    return max(
        ds.data_vars.items(), 
        key=lambda v: v[1].size
    )[0]


def _get_optimal_chunks(ds: xr.Dataset):
    sizes = ds[_get_biggest_var(ds)].sizes

    if 'lev' in sizes:
        chunks = {
            'time': 60,
            'lev': 32,
            'lat': -1,
            'lon': -1
        }
    elif 'plev' in sizes:
        chunks = {
            'time': 60,
            'plev': 32,
            'lat': -1,
            'lon': -1
        }
    else:
        chunks = {
            'time': 1980,
            'lat': -1,
            'lon': -1
        }

    chunks = {k: v for k, v in chunks.items() if k in sizes}
    return chunks


CESM2NameParts = namedtuple('CESM2NameParts', ['start', 'scenario', 'ensemble', 'variable', 'date', 'end'])

class CESM2Path(Path):
    _flavour = type(Path())._flavour

    def __init__(self, *args, **kwargs):
        # super().__init__()
        super().__init__(*args, **kwargs)

        name = self.name
        self._name_parts = self.__class__.parse_name(name)
    
    def __getattr__(self, name: str):
        np = object.__getattribute__(self, '_name_parts')
        return object.__getattribute__(np, name)
    
    @staticmethod
    def parse_name(name):
        # b.e21.BSSP370cmip6.f09_g17.LE2-1301.005.cam.h0.OMEGA.201501-210012.nc
        sn = str(name).split('.')

        start = '.'.join(sn[:2])
        scenario = sn[2]
        ensemble = '.'.join(sn[3:8])
        variable = sn[8]
        date = sn[9]
        end = '.'.join(sn[10:])

        return CESM2NameParts(start, scenario, ensemble, variable, date, end)

    def replace(self, **new_names):
        new_name = '.'.join(self._name_parts._replace(**new_names))
        return self.__class__(self.with_name(new_name))
    
    def with_variable(self, variable):
        return self.replace(variable=variable)

    def with_date(self, date):
        return self.replace(date=date)

    def as_date_glob(self):
        return self.with_date('*')
    


class ScenarioPath(Path):
    _flavour = type(Path())._flavour

    def __init__(self, *args, **kwargs):
        # super().__init__()
        super().__init__(*args, **kwargs)

        name = self.name
        scenario, variable = self.__class__.parse_name(name)
        
        self.scenario = scenario
        self.variable = variable

    @staticmethod
    def parse_name(name):
        # c.BSSP370cmip6.OMEGA.nc
        sn = name.split('.')

        scenario = sn[1]
        variable = sn[2]

        return scenario, variable
    
    @classmethod
    def from_parts(cls, base_dir, scenario, variable):
        name = f'c.{scenario}.{variable}.nc'
        return cls(base_dir, name)


class FileInput:
    def __init__(self, fp: Union[CESM2Path, list[CESM2Path]], fp_is_glob=False, date=None) -> None:
        self.fp = fp
        self.fp_is_glob = fp_is_glob
        self.date = date

        self.data = None

    def template_fp(self, output_dir: Path, new_variable):
        if self.fp_is_glob:
            new_fp = self.fp.replace(date=self.date, variable=new_variable)
        else:
            new_fp = self.fp.with_variable(new_variable)
        return output_dir / new_fp.name

    def load_data(self, chunks=None, preprocess=None):
        if self.data is None:
            if self.fp_is_glob:
                data = xr.open_mfdataset(
                    str(self.fp), 
                    concat_dim="time", combine="nested",
                    data_vars='minimal', coords='minimal', 
                    compat='override', 
                    chunks=chunks
                )
            else:
                data = xr.open_dataset(self.fp, chunks=chunks)

            if chunks is None:
                chunks = _get_optimal_chunks(data)
            
            self.data = data.chunk(chunks)
        
        if preprocess is not None:
            return preprocess(self.data)
        else:
            return self.data
        
    def close(self):
        if self.data is not None:
            self.data.close()
    
    def __del__(self):
        self.close()


class FileGroupInput:
    def __init__(self, children, name=None) -> None:
        self.name = name
        self.children: dict[str, FileGroupInput | FileInput] = children
        self.data = None

    def load_data(self, chunks=None, preprocess=None):
        if self.data is not None:
            return self.data
        else:
            data_children = (c.load_data(chunks=chunks, preprocess=preprocess) for c in self.children.values())
            self.data = xr.concat(data_children, dim=self.name)
            return self.data
        
    def __getitem__(self, key):
        return self.children[key]
    
    def keys(self):
        return sorted(self.children.keys())
    
    def get(self, i):
        return self.children[self.keys()[i]]
    
    def close(self):
        for child in self.children.values():
            child.close()
    
    def __del__(self):
        self.close()



class CESM2Var:
    def __init__(self, data_dir: Union[Path, str]) -> None:
        data_dir = Path(data_dir)
        
        self.fps = sorted(map(ScenarioPath, data_dir.glob('*.nc')))
        self.groups = self.parse_fps(self.fps)
        self.filegroup = self.build_filegroup()
    
    @staticmethod
    def parse_fps(fps: list[CESM2Path]):
        groups = {}
        for fp in fps:
            groups[fp.scenario] = fp
        return groups
    
    def build_filegroup(self):
        all_scenarios = {}
        for scenario, fp in self.groups.items():
            all_scenarios[scenario] = FileInput(fp)
        
        return FileGroupInput(all_scenarios, 'scenario')
    
    def __iter__(self):
        for scenario, fi_sce in self.filegroup.children.items():
            yield fi_sce

    def scenarios(self):
        # iterate through the seasons, duplicating if need be 
        return self.__iter__()



class CESM2VarEns:
    def __init__(self, data_dir: Union[Path, str]) -> None:
        data_dir = Path(data_dir)
        
        self.fps = sorted(map(CESM2Path, data_dir.glob('*.nc')))
        self.groups = self.parse_fps(self.fps)
        self.filegroup = self.build_filegroup()
    
    @staticmethod
    def parse_fps(fps: list[CESM2Path]):
        groups = defaultdict(lambda: defaultdict(lambda: dict()))
        for fp in fps:
            groups[fp.scenario][fp.ensemble][fp.date] = fp
        return groups
    
    def build_filegroup(self):
        all_scenarios = {}
        for scenario, ens in self.groups.items():
            all_ensembles = {}
            for ensemble, data in ens.items():
                if len(data) > 1:
                    fp = list(data.values())[0].as_date_glob()
                    date_range = _get_date_range(sorted(data.keys()))
                    f = FileInput(fp, fp_is_glob=True, date=date_range)
                else:
                    fp = list(data.values())[0]
                    f = FileInput(fp)
                
                all_ensembles[ensemble] = f
            
            all_scenarios[scenario] = FileGroupInput(all_ensembles, 'ensemble')
        
        return FileGroupInput(all_scenarios, 'scenario')
    
    def __iter__(self):
        for scenario, fg_sce in self.filegroup.children.items():
            for ensemble, fi_mem in fg_sce.children.items():
                yield fi_mem

    def scenarios(self):
        # iterate through the seasons, duplicating if need be 
        for scenario, fg_sce in self.filegroup.children.items():
            yield fg_sce

    def members(self):
        return self.__iter__()


def open_dataset_chunk(fp):
    ds = xr.open_dataset(fp)
    chunks = _get_optimal_chunks(ds)
    return ds.chunk(chunks)
