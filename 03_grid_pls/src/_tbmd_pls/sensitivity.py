"""Coefficient sensitivity across latent counts, target scales and representations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .datasets import load_grid,analysis_frame,target_values,sha256
from . import pls
from .workflows import write_table


def run_coefficient_sensitivity(root,result_folder):
    root=Path(root);out=Path(result_folder)
    grid=load_grid(root)
    rows,transform_rows,warnings=[] ,[],[]
    def record(fit,names,expressions,signs,tag,scope):
        beta=fit.model.coef_.ravel()
        if not np.isfinite(beta).all(): raise ValueError('Nonfinite coefficient in sensitivity analysis')
        return [dict(tag,scope=scope,descriptor=n,feature_expression=e,beta=float(b),
                     target_coefficient_per_feature=float(b*fit.sy.scale_[0]/fit.sx.scale_[i]),
                     beta_sign_in_raw_coordinate=int(np.sign(b)*s))
                for i,(n,e,s,b) in enumerate(zip(names,expressions,signs,beta))]
    with threadpool_limits(limits=1):
        for r in pd.read_csv(out/'component_tests.csv').itertuples():
            frame=analysis_frame(grid,r.dataset,r.property)
            x,names,expr,signs=pls.make_features(frame,phi=r.phi,drop=None if r.drop=='none' else r.drop)
            z=target_values(frame,r.target_scale)
            tag=dict(dataset=r.dataset,property=r.property,target_scale=r.target_scale,
                     phi=r.phi,dropped_descriptor=r.drop,components=int(r.components))
            for scope,mask in [('full',np.ones(len(frame),dtype=bool))]+[(f'fold_{f}',frame.fold.to_numpy()!=f) for f in range(5)]:
                before=len(pls.FIT_WARNINGS)
                fitted=pls.fit_pls(x[mask],z[mask],int(r.components))
                rows+=record(fitted,names,expr,signs,tag,scope)
                for w in pls.FIT_WARNINGS[before:]:
                    warnings.append(dict(tag,scope=scope,coefficients_finite=bool(np.isfinite(fitted.model.coef_).all()),
                                         predictions_finite=bool(np.isfinite(fitted.predict(x)).all()),**w))
        for r in pd.read_csv(out/'screening.csv').itertuples():
            frame=analysis_frame(grid,r.dataset,r.property)
            x,names,expr,signs=pls.make_features(frame,phi=r.phi,energy=r.energy,t0=r.t0,theta=r.theta)
            fit=pls.fit_pls(x,target_values(frame,r.target_scale))
            tag=dict(dataset=r.dataset,property=r.property,candidate_id=r.candidate_id,target_scale=r.target_scale,
                     phi=r.phi,energy=r.energy,t0=r.t0,theta=r.theta,components=2)
            transform_rows+=record(fit,names,expr,signs,tag,'full')
    write_table(rows,out,'component_coefficients.csv')
    write_table(transform_rows,out,'transformation_coefficients.csv')
    (out/'coefficient_warning_context.json').write_text(json.dumps(warnings,indent=2),encoding='utf-8',newline='\n')
    manifest=dict(component_coefficient_rows=len(rows),transformation_coefficient_rows=len(transform_rows),
                  warning_count=len(warnings),source_sha256={f'03_grid_pls/src/_tbmd_pls/{name}':sha256(root/'03_grid_pls/src/_tbmd_pls'/name)
                    for name in ['sensitivity.py','pls.py','datasets.py']},
                  dataset_sha256=sha256(root/'03_grid_pls/grid/grid_dataset.npz'))
    (out/'coefficient_sensitivity_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8',newline='\n')
    return manifest


def verify_coefficient_sensitivity(root,result_folder,*,report_dir=None):
    """Verify every full-fit coefficient configuration using an independent pipeline."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.cross_decomposition import PLSRegression
    import warnings
    root=Path(root);out=Path(result_folder)
    manifest=json.loads((out/'coefficient_sensitivity_manifest.json').read_text())
    for path,digest in manifest['source_sha256'].items(): assert sha256(root/path)==digest
    assert manifest['dataset_sha256']==sha256(root/'03_grid_pls/grid/grid_dataset.npz')
    coefficients=pd.read_csv(out/'component_coefficients.csv')
    full=coefficients[coefficients.scope=='full']
    grid=load_grid(root);errors=[]
    with threadpool_limits(limits=1):
        for tag,table in full.groupby(['dataset','property','target_scale','phi','dropped_descriptor','components']):
            kind,prop,scale,phi,drop,k=tag
            frame=analysis_frame(grid,kind,prop)
            x,names,_,_=pls.make_features(frame,phi=phi,drop=None if drop=='none' else drop)
            z=target_values(frame,scale)
            estimator=TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),
                PLSRegression(n_components=int(k),scale=False,max_iter=1000,tol=1e-10)),transformer=StandardScaler())
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                estimator.fit(x,z)
            beta=estimator.regressor_.named_steps['plsregression'].coef_.ravel()
            saved=table.set_index('descriptor').reindex(names).beta.to_numpy()
            np.testing.assert_allclose(beta,saved,atol=1e-8,rtol=1e-8)
            errors.append(float(np.max(abs(beta-saved))))
    context=json.loads((out/'coefficient_warning_context.json').read_text())
    assert all(w['coefficients_finite'] and w['predictions_finite'] and w['components']>2 for w in context)
    result=dict(passed=True,independent_full_fit_configurations=len(errors),max_beta_error=max(errors),
                retained_higher_component_warnings=len(context))
    reports = Path(report_dir) if report_dir is not None else out
    reports.mkdir(parents=True, exist_ok=True)
    (reports/'coefficient_sensitivity_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
    return result
