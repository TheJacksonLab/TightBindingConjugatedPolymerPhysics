"""Named, matched grid datasets and common analysis-frame definitions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from .analysis import PROPERTIES

SEED = 20261004
KINDS = ['neutral', 'charged', 'response']
OPLS = ['Phi_1', 'Phi_2', 'Ed', 'Eb', 'Epi']
GENERATORS = ['Phi_2', 'Phi_1', 'Ed', 'Eb']  # Preserve the existing surface-ID order.


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_legacy_grid(neutral_path, charged_path, destination):
    """One-time conversion of the supplied trusted pickle-based arrays."""
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    frames = {}
    for kind, path in [('neutral', neutral_path), ('charged', charged_path)]:
        a = np.load(path, allow_pickle=True)
        pars = np.asarray([r[0] for r in a], dtype=float)
        mean = np.asarray([r[1] for r in a], dtype=float)
        sd = np.asarray([r[2] for r in a], dtype=float)
        cols = ['Phi_2', 'Phi_1', 'Ed', 'Eb']+(['t0'] if kind=='charged' else [])+['Epi', 'Theta_d']
        frame = pd.DataFrame(pars, columns=cols)
        for name, index in [('lambda_c',0), ('l',2), ('m',1), ('lambda_p',3), ('Ree',5), ('Rg',4)]:
            frame[name] = np.sqrt(mean[:,index]) if name=='Ree' else mean[:,index]
            frame['stored_std_'+('Ree2' if name=='Ree' else name)] = sd[:,index]
        frame['mean_Ree2'] = mean[:,5]
        if not np.isfinite(frame.to_numpy()).all() or frame.duplicated(cols).any():
            raise ValueError('Invalid or duplicate source rows.')
        frames[kind] = frame
    surfaces = frames['neutral'][GENERATORS].drop_duplicates().sort_values(GENERATORS).reset_index(drop=True)
    surfaces['surface_id'] = np.arange(len(surfaces))
    surfaces['fold'] = -1
    for f, (_, test) in enumerate(GroupKFold(5, shuffle=True, random_state=SEED).split(surfaces, groups=surfaces.surface_id)):
        surfaces.loc[test, 'fold'] = f
    for kind in frames:
        frames[kind] = frames[kind].merge(surfaces, on=GENERATORS, validate='many_to_one')
        frames[kind]['grid_row_id'] = np.arange(len(frames[kind]))
    neutral = frames['neutral']
    keys = GENERATORS+['Theta_d']
    lookup = neutral[keys+['grid_row_id', 'Epi']+PROPERTIES].rename(
        columns={p:'neutral_'+p for p in PROPERTIES}|{'grid_row_id':'neutral_row_id', 'Epi':'neutral_Epi'})
    charged = frames['charged'].merge(lookup, on=keys, validate='many_to_one', indicator=True)
    if not (charged._merge=='both').all() or not np.allclose(charged.Epi, charged.neutral_Epi, atol=1e-10, rtol=0):
        raise ValueError('Unmatched neutral/charged grid rows.')
    charged = charged.drop(columns=['_merge', 'neutral_Epi'])
    response = charged[OPLS+['t0', 'Theta_d', 'surface_id', 'fold', 'grid_row_id', 'neutral_row_id']].copy()
    for prop in PROPERTIES:
        response['difference_'+prop] = charged[prop]-charged['neutral_'+prop]
        response['log_ratio_'+prop] = np.log10(charged[prop]/charged['neutral_'+prop])
    frames.update(charged=charged, response=response)
    archive = {}
    for kind, frame in frames.items():
        frame.to_csv(dest/f'{kind}.csv', index=False, float_format='%.17g')
        archive[kind+'_values'] = frame.to_numpy(dtype=float)
        archive[kind+'_columns'] = np.asarray(frame.columns.tolist(), dtype=str)
    np.savez_compressed(dest/'grid_dataset.npz', **archive)
    surfaces.to_csv(dest/'surfaces.csv', index=False, float_format='%.17g')
    metadata = dict(rows={k:len(f) for k,f in frames.items()}, n_surfaces=len(surfaces),
                    source_sha256={'neutral':sha256(neutral_path), 'charged':sha256(charged_path)},
                    angles_unit='degree', energy_unit='kcal/mol', distance_unit='unit repeat-to-repeat bond length',
                    source_parameter_order={'neutral':['phi1_code','phi2_code','Ed','Eb','Epi','chain_theta'],
                                            'charged':['phi1_code','phi2_code','Ed','Eb','t0','Epi','chain_theta']},
                    coordinate_mapping='Phi_1=phi2_code (130..180); Phi_2=phi1_code (0..50)',
                    property_source_indices={'lambda_c':0,'l':2,'m':1,'lambda_p':3,'Rg':4,'mean_Ree2':5},
                    Ree_definition='sqrt(source mean_Ree2); source std_Ree2 is not a standard deviation of Ree',
                    stored_std_note='Retained without reinterpretation; original SD/SE and effective independence are not established. Not fitting weights.',
                    fold_design='5 surface-grouped folds, shuffled seed 20261004; variants of a surface never split across folds')
    (dest/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def load_grid(root, format='npz'):
    folder = Path(root)/'03_grid_pls/grid'
    if format=='csv':
        return {kind:pd.read_csv(folder/f'{kind}.csv', float_precision='round_trip') for kind in KINDS}
    if format!='npz':
        raise ValueError('format must be npz or csv')
    with np.load(folder/'grid_dataset.npz', allow_pickle=False) as data:
        frames = {kind:pd.DataFrame(data[kind+'_values'], columns=data[kind+'_columns']) for kind in KINDS}
    for f in frames.values():
        for col in ['surface_id', 'fold', 'grid_row_id', 'neutral_row_id']:
            if col in f:
                f[col] = f[col].astype(int)
    return frames


def analysis_frame(grid, kind, prop):
    if kind not in KINDS or prop not in PROPERTIES:
        raise ValueError((kind, prop))
    source = grid['neutral'] if kind=='neutral' else grid['charged']
    names = OPLS+([] if kind=='neutral' else ['t0'])+['Theta_d']
    cols = names+['surface_id','fold', prop]+(['neutral_'+prop] if kind=='response' else [])
    frame = source[cols].copy()
    if prop in PROPERTIES[:3]:
        keys = [c for c in names if c!='Theta_d']+['surface_id','fold']
        values = [prop]+(['neutral_'+prop] if kind=='response' else [])
        # No orientation information is lost: all four Theta_d values are exactly equal.
        if source.groupby(keys)[prop].nunique().max()!=1:
            raise ValueError('Orientation property unexpectedly depends on Theta_d.')
        frame = frame.groupby(keys, as_index=False)[values].mean()
    frame = frame.sort_values([c for c in GENERATORS+['t0','Theta_d'] if c in frame]).reset_index(drop=True)
    frame['sample_id'] = np.arange(len(frame))
    frame['actual_physical'] = frame[prop]
    if kind=='response':
        frame['y0'] = frame['neutral_'+prop]
        frame['actual_delta'] = frame[prop]-frame.y0
    return frame


def target_values(frame, transform):
    y = frame.actual_physical.to_numpy()
    if transform=='raw': return y.copy()
    if transform=='log10':
        if (y<=0).any(): raise ValueError('log10 requires positive property')
        return np.log10(y)
    y0 = frame.y0.to_numpy()
    if transform=='difference': return y-y0
    if (y0<=0).any() or (y<=0).any(): raise ValueError('Ratios require positive states')
    if transform=='ratio': return y/y0
    if transform=='log_ratio': return np.log10(y/y0)
    raise ValueError(transform)


def physical_prediction(z, frame, transform):
    if transform=='raw': return np.asarray(z).copy()
    if transform=='log10': return 10.**np.asarray(z)
    if transform=='difference': return frame.y0.to_numpy()+z
    if transform=='ratio': return frame.y0.to_numpy()*z
    if transform=='log_ratio': return frame.y0.to_numpy()*10.**np.asarray(z)
    raise ValueError(transform)
