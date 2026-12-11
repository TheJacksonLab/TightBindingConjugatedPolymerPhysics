"""Unified robustness tests; all coordinates follow final manuscript order."""
from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .analysis import PROPERTIES
from .datasets import KINDS, OPLS, SEED, load_grid, analysis_frame, target_values
from .pls import make_features, fit_pls, grouped_cv, describe_fit, performance, FIT_WARNINGS
from .workflows import final_scale, write_table, run_manifest


def target_candidates(kind):
    return ['difference','ratio','log_ratio'] if kind=='response' else ['raw','log10']


def transformation_candidates(kind, prop, scales):
    rows=[]
    for scale,phi,energy,t0,theta in itertools.product(scales,['raw','abs_cos'],['raw','exp'],
            ['raw'] if kind=='neutral' else ['raw','exp'],['raw'] if prop in PROPERTIES[:3] else ['raw','abs_cos']):
        rows.append(dict(candidate_id=f'{scale}__phi_{phi}__E_{energy}__t0_{t0}__theta_{theta}',
            target_scale=scale,phi=phi,energy=energy,t0=t0,theta=theta,
            n_exp_groups=int(energy=='exp')+int(kind!='neutral' and t0=='exp'),
            phi_raw_penalty=int(phi=='raw'),theta_raw_penalty=int(prop not in PROPERTIES[:3] and theta=='raw')))
    return rows


def choose(table):
    """Historical one-SE preference, explicitly independent of coefficient signs."""
    table=table[table.finite_predictions & np.isfinite(table.physical_RMSE)].copy()
    if table.empty: raise ValueError('No finite candidate')
    best=table.sort_values(['physical_RMSE','candidate_id']).iloc[0]
    cutoff=best.physical_RMSE**2+best.physical_MSE_SE
    admitted=table[table.physical_RMSE**2<=cutoff]
    chosen=admitted.sort_values(['n_exp_groups','phi_raw_penalty','theta_raw_penalty','physical_MAE','candidate_id']).iloc[0]
    return chosen.to_dict()


def run_robustness(root,destination=None,force=False):
    root=Path(root); out=Path(destination) if destination else root/'03_grid_pls/outputs/robustness'
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((root/'03_grid_pls/final_pls_settings.json').read_text())
    grid=load_grid(root)
    all_tables={k:[] for k in ['component_tests','target_scale_tests','screening','selected_models',
                              'nested_selections','nested_metrics','feature_audit','equivalence_checks',
                              'one_group_contrasts','selected_coefficients','selected_drop_one',
                              'selected_drop_coefficients','selected_bootstrap','selected_bootstrap_stability']}
    signature=run_manifest(root,'robustness',coordinate_definition='raw manuscript Phi_1/Phi_2',
        selection='physical MSE one-SE preference; outer 5/inner 4 surface folds',
        scope='All target representations tested equally for every property; final baseline used for paired contrasts.')
    with threadpool_limits(limits=1):
        for kind,prop in itertools.product(KINDS,PROPERTIES):
            tag=dict(dataset=kind,property=prop)
            case=out/'cases'/f'{kind}__{prop}'; case.mkdir(parents=True,exist_ok=True)
            if not force and (case/'complete.json').exists() and json.loads((case/'complete.json').read_text())==signature:
                for name in all_tables: all_tables[name]+=pd.read_csv(case/(name+'.csv'),float_precision='round_trip').to_dict('records')
                print('CACHED',kind,prop,flush=True); continue
            rows={k:[] for k in all_tables}
            df=analysis_frame(grid,kind,prop)
            final=final_scale(cfg,kind,prop)
            # Raw/log state and difference/ratio/log-ratio response are tested for all properties.
            for scale,phi,drop in itertools.product(target_candidates(kind),['raw','abs_cos'],[None,'Epi']):
                x,names,expr,signs=make_features(df,phi=phi,drop=drop)
                z=target_values(df,scale)
                maxk=min(np.linalg.matrix_rank(StandardScaler().fit_transform(x[df.fold!=f])) for f in range(5))
                for k in range(1,min(x.shape[1],maxk)+1):
                    met,_,_,_=grouped_cv(df,x,z,scale,k)
                    rows['component_tests'].append(dict(tag,target_scale=scale,phi=phi,drop=drop or 'none',components=k,**met))
            for scale in target_candidates(kind):
                x,*_=make_features(df)
                met,_,_,_=grouped_cv(df,x,target_values(df,scale),scale)
                rows['target_scale_tests'].append(dict(tag,target_scale=scale,**met))
            candidates=transformation_candidates(kind,prop,target_candidates(kind))
            matrices={}; targets={s:target_values(df,s) for s in target_candidates(kind)}
            seen=set()
            for c in candidates:
                x,names,expr,signs=make_features(df,**{k:c[k] for k in ['phi','energy','t0','theta']})
                matrices[c['candidate_id']]=x
                z=targets[c['target_scale']]
                met,_,_,_=grouped_cv(df,x,z,c['target_scale'])
                rows['screening'].append(dict(tag,**c,**met))
                xs=StandardScaler().fit_transform(x)
                for i,name in enumerate(names):
                    key=(name,expr[i])
                    if key in seen: continue
                    seen.add(key)
                    v=x[:,i]; deviation=(v-v.mean())**2
                    top=max(1,int(np.ceil(len(v)*.01)))
                    rows['feature_audit'].append(dict(tag,descriptor=name,expression=expr[i],minimum=float(v.min()),maximum=float(v.max()),
                        n_unique=len(np.unique(v)),max_abs_standardized=float(np.abs(xs[:,i]).max()),
                        top_one_percent_variance_share=float(np.sort(deviation)[-top:].sum()/deviation.sum()),
                        first_matrix_condition=float(np.linalg.cond(xs))))
            screening=pd.DataFrame(rows['screening'])
            picked=choose(screening)
            rows['selected_models'].append(dict(picked,selection_scope='full-data screening; not the frozen final model'))
            selected_config = {k:picked[k] for k in ['phi','energy','t0','theta']}
            xx,nn,ee,ss = make_features(df,**selected_config)
            zz = targets[picked['target_scale']]
            cf = describe_fit(fit_pls(xx,zz),nn,ee,ss)
            rows['selected_coefficients'] += cf.assign(**tag,target_scale=picked['target_scale']).to_dict('records')
            for drop in [None]+OPLS:
                dx,dn,de,ds=make_features(df,**selected_config,drop=drop)
                dm,_,_,_=grouped_cv(df,dx,zz,picked['target_scale'])
                rows['selected_drop_one'].append(dict(tag,dropped_descriptor=drop or 'none',target_scale=picked['target_scale'],**dm))
                dc=describe_fit(fit_pls(dx,zz),dn,de,ds)
                rows['selected_drop_coefficients'] += dc.assign(**tag,dropped_descriptor=drop or 'none').to_dict('records')
            surface_ids=np.sort(df.surface_id.unique())
            group_rows={s:np.flatnonzero(df.surface_id.to_numpy()==s) for s in surface_ids}
            draws=np.random.default_rng(SEED+200).choice(surface_ids,size=(200,len(surface_ids)),replace=True)
            sb=[]
            for iteration,ids in enumerate(draws):
                indices=np.concatenate([group_rows[s] for s in ids])
                sb+=describe_fit(fit_pls(xx[indices],zz[indices]),nn).assign(iteration=iteration).to_dict('records')
            sb=pd.DataFrame(sb)
            rows['selected_bootstrap']+=sb.assign(**tag).to_dict('records')
            for r in cf.itertuples():
                vals=sb[sb.descriptor==r.descriptor]
                rows['selected_bootstrap_stability'].append(dict(tag,descriptor=r.descriptor,beta=r.beta,
                    beta_p025=float(vals.beta.quantile(.025)),beta_p975=float(vals.beta.quantile(.975)),
                    same_sign=float((np.sign(vals.beta)==np.sign(r.beta)).mean()),
                    top_two_fraction=float((vals.abs_beta_rank<=2).mean())))
            # Fixed final target baseline isolates each input-group transformation.
            base=next(c for c in candidates if c['target_scale']==final and all(c[k]=='raw' for k in ['phi','energy','t0','theta']))
            bm=screening[screening.candidate_id==base['candidate_id']].iloc[0]
            for group,mode in [('phi','abs_cos'),('energy','exp'),('t0','exp'),('theta','abs_cos')]:
                if group=='t0' and kind=='neutral' or group=='theta' and prop in PROPERTIES[:3]: continue
                alt=next(c for c in candidates if c['target_scale']==final and c[group]==mode and all(c[k]=='raw' for k in ['phi','energy','t0','theta'] if k!=group))
                am=screening[screening.candidate_id==alt['candidate_id']].iloc[0]
                rows['one_group_contrasts'].append(dict(tag,group=group,alternative=mode,baseline_target_scale=final,
                    baseline_RMSE=bm.RMSE,alternative_RMSE=am.RMSE,Q2_change=am.Q2-bm.Q2,
                    physical_RMSE_change_percent=100*(am.physical_RMSE/bm.physical_RMSE-1)))
            # Signed cos and abs(cos), and the historical affine reflection.
            x,names,_,_=make_features(df)
            z=targets[final]
            _,_,baseline,_=grouped_cv(df,x,z,final)
            reflection=x.copy(); reflection[:,0]=180-reflection[:,0]
            _,_,pp,_=grouped_cv(df,reflection,z,final)
            rows['equivalence_checks'].append(dict(tag,check='Phi_1 affine reflection',max_abs_prediction_error=float(np.max(abs(pp-baseline)))))
            cosine=x.copy(); absolute=x.copy()
            for i,name in enumerate(names):
                if name in ['Phi_1','Phi_2','Theta_d']:
                    cosine[:,i]=np.cos(np.deg2rad(x[:,i])); absolute[:,i]=np.abs(cosine[:,i])
            _,_,p1,_=grouped_cv(df,cosine,z,final); _,_,p2,_=grouped_cv(df,absolute,z,final)
            rows['equivalence_checks'].append(dict(tag,check='signed cosine vs absolute cosine on sampled ranges',max_abs_prediction_error=float(np.max(abs(p1-p2)))))
            # Candidate selection repeated entirely inside each outer training set.
            outer_physical=np.empty(len(df)); outer_delta=np.empty(len(df))
            outer_target_parts=[]
            for outer in range(5):
                train=np.flatnonzero(df.fold.to_numpy()!=outer); test=np.flatnonzero(df.fold.to_numpy()==outer)
                inner=df.iloc[train].copy().reset_index(drop=True)
                surfaces=np.sort(inner.surface_id.unique())
                mapping={}
                for f,(_,idx) in enumerate(GroupKFold(4,shuffle=True,random_state=SEED+100+outer).split(surfaces,groups=surfaces)):
                    mapping.update({int(s):f for s in surfaces[idx]})
                inner['inner_fold']=inner.surface_id.map(mapping)
                inner_rows=[]
                for c in candidates:
                    met,_,_,_=grouped_cv(inner,matrices[c['candidate_id']][train],targets[c['target_scale']][train],c['target_scale'],fold_column='inner_fold')
                    inner_rows.append(dict(c,**met))
                chosen=choose(pd.DataFrame(inner_rows))
                rows['nested_selections'].append(dict(tag,outer_fold=outer,**chosen))
                xx=matrices[chosen['candidate_id']]; zz=targets[chosen['target_scale']]
                ff=fit_pls(xx[train],zz[train]); pp=ff.predict(xx[test])
                from .datasets import physical_prediction
                phys=physical_prediction(pp,df.iloc[test],chosen['target_scale'])
                outer_physical[test]=phys
                if 'y0' in df: outer_delta[test]=phys-df.y0.iloc[test].to_numpy()
                outer_target_parts.append((chosen['target_scale'],test,pp))
            y=df.actual_physical.to_numpy()
            from sklearn.metrics import r2_score
            nm=dict(tag,n_samples=len(df),physical_RMSE=float(np.sqrt(np.mean((y-outer_physical)**2))),
                    physical_MAE=float(np.mean(np.abs(y-outer_physical))),physical_R2=float(r2_score(y,outer_physical)),
                    target_scales_selected=';'.join(sorted({s for s,_,_ in outer_target_parts})))
            if len({s for s,_,_ in outer_target_parts})==1:
                scale=outer_target_parts[0][0]; pp=np.empty(len(df))
                for _,test,v in outer_target_parts: pp[test]=v
                nm['Q2_on_common_selected_target']=float(r2_score(targets[scale],pp))
            else: nm['Q2_on_common_selected_target']=np.nan
            if 'y0' in df: nm['delta_R2']=float(r2_score(y-df.y0.to_numpy(),outer_delta))
            rows['nested_metrics'].append(nm)
            write_table(pd.DataFrame({'sample_id':df.sample_id,'surface_id':df.surface_id,'fold':df.fold,'actual_physical':y,'nested_oof_physical':outer_physical}),case,'nested_predictions.csv')
            for name,values in rows.items():
                write_table(values,case,name+'.csv')
                all_tables[name]+=values
            (case/'complete.json').write_text(json.dumps(signature,indent=2),encoding='utf-8')
            print(f'ROBUST {kind} {prop}: {len(candidates)} transforms; nested 5x4 complete',flush=True)
    for name,rows in all_tables.items(): write_table(rows,out,name+'.csv')
    (out/'manifest.json').write_text(json.dumps(signature,indent=2),encoding='utf-8')
    write_table(FIT_WARNINGS,out,'fit_warnings.csv') if FIT_WARNINGS else (out/'fit_warnings.json').write_text('[]')
    return pd.DataFrame(all_tables['nested_metrics'])
