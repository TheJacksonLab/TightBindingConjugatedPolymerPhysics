"""Reproducible final models and descriptive robustness diagnostics."""
from pathlib import Path
import itertools
import json
import platform
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .analysis import PROPERTIES
from .datasets import load_grid, analysis_frame, target_values, KINDS, OPLS, GENERATORS, SEED, sha256
from .pls import fit_pls, make_features, grouped_cv, describe_fit, export_model, performance, FIT_WARNINGS


def write_table(rows, folder, name):
    table = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    table.to_csv(folder/name, index=False, float_format='%.17g')
    return table


def run_manifest(root, mode, **more):
    root = Path(root)
    files = ['02_tbmd_simulation/src/tbmd/analysis.py']
    files.extend(f'03_grid_pls/src/_tbmd_pls/{name}' for name in
                 ['datasets.py','pls.py','workflows.py','robustness.py'])
    sources = {path: sha256(root/path) for path in files}
    return dict(mode=mode, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, dataset_sha256=sha256(root/'03_grid_pls/grid/grid_dataset.npz'),
                final_config_sha256=sha256(root/'03_grid_pls/final_pls_settings.json'),
                source_sha256=sources, **more)


def final_scale(cfg, kind, prop):
    return cfg['response_target_scales' if kind=='response' else 'absolute_target_scales'][prop]


def raw_grid_checks(frame, z):
    generators = [c for c in GENERATORS+['t0','Theta_d'] if c in frame]
    rows = []
    tmp = frame.assign(_target=z)
    for name in generators:
        groups = [c for c in generators if c!=name]
        slopes = []
        for _, block in tmp.groupby(groups,sort=False):
            block = block.sort_values(name)
            dx = np.diff(block[name].to_numpy())
            dy = np.diff(block._target.to_numpy())
            slopes.extend((dy[dx!=0]/dx[dx!=0]).tolist())
        v = np.asarray(slopes)
        rows.append(dict(descriptor=name,n_adjacent_pairs=len(v),positive_fraction=float(np.mean(v>0)),
                         negative_fraction=float(np.mean(v<0)),zero_fraction=float(np.mean(v==0)),
                         median_target_slope=float(np.median(v))))
    return rows


def run_final_analysis(root, destination=None, bootstrap_replicates=200):
    root = Path(root)
    out = Path(destination) if destination else root/'03_grid_pls/outputs/final_analysis'
    cfg = json.loads((root/'03_grid_pls/final_pls_settings.json').read_text())
    grid = load_grid(root)
    surfaces = grid['neutral'].surface_id.unique()
    draws = np.random.default_rng(SEED+200).choice(np.sort(surfaces),size=(bootstrap_replicates,len(surfaces)),replace=True)
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'bootstrap_surface_ids.npy',draws,allow_pickle=False)
    tables = {n:[] for n in ['validation','coefficients','fold_metrics','bootstrap_stability','coefficient_ratios',
                             'drop_one_metrics','drop_one_coefficients','drop_one_subgroups','coefficient_sensitivity',
                             'extrema','endpoint_checks','raw_grid_checks']}
    with threadpool_limits(limits=1):
        for kind, prop in itertools.product(KINDS,PROPERTIES):
            tag = dict(dataset=kind,property=prop)
            folder = out/'cases'/f'{kind}__{prop}'; folder.mkdir(parents=True,exist_ok=True)
            df = analysis_frame(grid,kind,prop)
            scale = final_scale(cfg,kind,prop)
            z = target_values(df,scale)
            x,names,expr,signs = make_features(df)
            met,folds,oof,foldbeta = grouped_cv(df,x,z,scale)
            fit = fit_pls(x,z)
            coeff = describe_fit(fit,names,expr,signs)
            export_model(fit,names,folder)
            fitted = fit.predict(x)
            scores = fit.scores(x)
            proj = df[[c for c in OPLS+['t0','Theta_d','surface_id','fold','sample_id','actual_physical','y0'] if c in df]].copy()
            proj['actual_target'],proj['fitted_target'],proj['oof_target'] = z,fitted,oof
            proj['PLS1'],proj['PLS2'] = scores[:,0],scores[:,1]
            write_table(proj,folder,'projection.csv')
            write_table(pd.DataFrame(foldbeta,columns=names).assign(fold=np.arange(5)),folder,'fold_coefficients.csv')
            met.update(modeling_scale=scale,n_samples=len(df),n_surfaces=df.surface_id.nunique(),n_descriptors=len(names),
                       fitted_R2=float(sklearn.metrics.r2_score(z,fitted)),
                       feature_condition=float(np.linalg.cond((x-x.mean(0))/x.std(0))))
            tables['validation'].append(dict(tag,**met))
            tables['coefficients'] += coeff.assign(**tag).to_dict('records')
            tables['fold_metrics'] += folds.assign(**tag).to_dict('records')
            group_rows = {s:np.flatnonzero(df.surface_id.to_numpy()==s) for s in surfaces}
            boot = []
            for b, ids in enumerate(draws):
                indices = np.concatenate([group_rows[s] for s in ids])
                bf = fit_pls(x[indices],z[indices])
                boot += describe_fit(bf,names).assign(iteration=b).to_dict('records')
            boot = pd.DataFrame(boot)
            write_table(boot,folder,'bootstrap_coefficients.csv')
            stability = []
            for row in coeff.itertuples():
                vals = boot[boot.descriptor==row.descriptor]
                stability.append(dict(descriptor=row.descriptor,beta=row.beta,VIP=row.VIP,
                    bootstrap_same_sign=float((np.sign(vals.beta)==np.sign(row.beta)).mean()),
                    fold_same_sign=float((np.sign(foldbeta[:,names.index(row.descriptor)])==np.sign(row.beta)).mean()),
                    beta_p025=float(vals.beta.quantile(.025)),beta_p975=float(vals.beta.quantile(.975)),
                    top_two_fraction=float((vals.abs_beta_rank<=2).mean())))
            bp = boot.pivot(index='iteration',columns='descriptor',values='beta').abs()
            beta = coeff.set_index('descriptor').beta
            for a,b in itertools.combinations(names,2):
                ratio = bp[a].to_numpy()/np.maximum(bp[b].to_numpy(),1e-15)
                tables['coefficient_ratios'].append(dict(tag,descriptor_a=a,descriptor_b=b,
                    abs_beta_ratio=float(abs(beta[a])/max(abs(beta[b]),1e-15)),ratio_p025=float(np.quantile(ratio,.025)),
                    ratio_p975=float(np.quantile(ratio,.975)),fraction_a_ge_10_b=float(np.mean(ratio>=10)),
                    fraction_b_ge_10_a=float(np.mean(ratio<=.1))))
            dropped_coeff = []
            for drop in [None]+OPLS:
                if drop is None: dm,pred,dc = met,oof,coeff
                else:
                    xx,nn,ee,ss = make_features(df,drop=drop)
                    dm,_,pred,_ = grouped_cv(df,xx,z,scale)
                    dc = describe_fit(fit_pls(xx,z),nn,ee,ss)
                    dropped_coeff += dc.to_dict('records')
                label = drop or 'none'
                tables['drop_one_metrics'].append(dict(tag,dropped_descriptor=label,**dm,
                    target_RMSE_change_percent=100*(dm['RMSE']/met['RMSE']-1),
                    physical_RMSE_change_percent=100*(dm['physical_RMSE']/met['physical_RMSE']-1)))
                tables['drop_one_coefficients'] += dc.assign(**tag,dropped_descriptor=label).to_dict('records')
                symmetric = np.isclose(df.Phi_1+df.Phi_2,180)
                for subgroup, mask in [('symmetric',symmetric),('nonsymmetric',~symmetric)]:
                    tables['drop_one_subgroups'].append(dict(tag,dropped_descriptor=label,subgroup=subgroup,
                        n_samples=int(mask.sum()),**performance(z[mask],pred[mask],df.loc[mask],scale)))
            dropped_coeff = pd.DataFrame(dropped_coeff)
            for row in stability:
                name = row['descriptor']
                vals = dropped_coeff[dropped_coeff.descriptor==name].beta
                row['drop_one_same_sign'] = float((np.sign(vals)==np.sign(row['beta'])).mean())
                row['stable_sign'] = bool(row['bootstrap_same_sign']>=.95 and row['drop_one_same_sign']==1)
                tables['coefficient_sensitivity'].append(dict(tag,descriptor=name,beta=row['beta'],
                    drop_one_beta_min=float(vals.min()),drop_one_beta_max=float(vals.max()),
                    drop_one_same_sign=row['drop_one_same_sign']))
            tables['bootstrap_stability'] += [dict(tag,**r) for r in stability]
            low = prop=='m'
            index = int(np.argmin(z) if low else np.argmax(z))
            threshold = np.quantile(z,.01 if low else .99)
            top = z<=threshold if low else z>=threshold
            for extremum, i in [('minimum',int(np.argmin(z))),('maximum',int(np.argmax(z)))]:
                tables['extrema'].append(dict(tag,extremum=extremum,**proj.iloc[i].to_dict()))
            for row in stability:
                name = row['descriptor']; direction = np.sign(row['beta'])*(-1 if low else 1)
                endpoint = float(df[name].max() if direction>0 else df[name].min())
                exact = bool(np.isclose(df[name].iloc[index],endpoint))
                anytop = bool(np.isclose(df.loc[top,name],endpoint).any())
                tables['endpoint_checks'].append(dict(tag,descriptor=name,beta=row['beta'],
                    desired_extremum='minimum' if low else 'maximum',stable_sign=row['stable_sign'],
                    above_beta_0_1=bool(abs(row['beta'])>=.1),coefficient_endpoint=endpoint,
                    extremum_descriptor_value=float(df[name].iloc[index]),exact_extremum_matches=exact,
                    top_one_percent_has_endpoint=anytop,top_one_percent_count=int(top.sum()),
                    extremum_at_PLS1_endpoint=bool(np.isclose(scores[index,0],scores[:,0].min() if low else scores[:,0].max()))))
            tables['raw_grid_checks'] += [dict(tag,**r) for r in raw_grid_checks(df,z)]
            print(f'FINAL {kind} {prop}: Q2={met["Q2"]:.4f}, bootstrap={bootstrap_replicates}',flush=True)
    for name,rows in tables.items(): write_table(rows,out,name+'.csv')
    coeff = pd.DataFrame(tables['coefficients'])
    similarities = []
    for kind in KINDS:
        for a,b,sign in [('lambda_c','l',1),('lambda_c','m',-1),('l','m',-1),('lambda_p','Ree',1),('lambda_p','Rg',1),('Ree','Rg',1)]:
            aa=coeff[(coeff.dataset==kind)&(coeff.property==a)].set_index('descriptor')
            bb=coeff[(coeff.dataset==kind)&(coeff.property==b)].set_index('descriptor').reindex(aa.index)
            av,bv=aa.beta.to_numpy(),bb.beta.to_numpy()*sign
            similarities.append(dict(dataset=kind,property_a=a,property_b=b,expected_sign=sign,
                beta_cosine=float(av@bv/(np.linalg.norm(av)*np.linalg.norm(bv))),VIP_rank_spearman=float(spearmanr(aa.VIP,bb.VIP).statistic)))
    write_table(similarities,out,'property_family_similarity.csv')
    write_table(FIT_WARNINGS,out,'fit_warnings.csv') if FIT_WARNINGS else (out/'fit_warnings.json').write_text('[]')
    manifest = run_manifest(root,'final',bootstrap_replicates=bootstrap_replicates,cases=18,
                            metric_scale='Q2/RMSE/MAE on unstandardized modeling scale; physical metrics separately named')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return pd.DataFrame(tables['validation'])
