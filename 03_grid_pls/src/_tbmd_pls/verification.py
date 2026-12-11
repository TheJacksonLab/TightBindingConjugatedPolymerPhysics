"""Independent scikit-learn pipelines verify exported full fits and OOF results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
from .datasets import load_grid,analysis_frame,target_values,sha256
from .pls import make_features,predict_exported


def verify_final(root,result_folder,*,report_dir=None):
    root=Path(root);folder=Path(result_folder)
    manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['dataset_sha256']==sha256(root/'03_grid_pls/grid/grid_dataset.npz')
    assert manifest['final_config_sha256']==sha256(root/'03_grid_pls/final_pls_settings.json')
    for path,digest in manifest['source_sha256'].items(): assert sha256(root/path)==digest
    metrics=pd.read_csv(folder/'validation.csv')
    grid=load_grid(root)
    checks=[]
    def estimator():
        return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),
            PLSRegression(n_components=2,scale=False,max_iter=1000,tol=1e-10)),transformer=StandardScaler())
    with threadpool_limits(limits=1):
        for row in metrics.itertuples():
            frame=analysis_frame(grid,row.dataset,row.property)
            x,names,_,_=make_features(frame)
            z=target_values(frame,row.modeling_scale)
            splits=[(np.flatnonzero(frame.fold!=f),np.flatnonzero(frame.fold==f)) for f in range(5)]
            pred=cross_val_predict(estimator(),x,z,cv=splits).ravel()
            case=folder/'cases'/f'{row.dataset}__{row.property}'
            projection=pd.read_csv(case/'projection.csv',float_precision='round_trip')
            error=float(np.max(abs(pred-projection.oof_target)))
            np.testing.assert_allclose(pred,projection.oof_target,atol=1e-8,rtol=1e-8)
            assert np.isclose(r2_score(z,pred),row.Q2)
            assert np.isclose(np.sqrt(np.mean((z-pred)**2)),row.RMSE)
            assert np.isclose(np.mean(abs(z-pred)),row.MAE)
            with np.load(case/'model_parameters.npz',allow_pickle=False) as parameters:
                direct,scores=predict_exported(parameters,x)
                np.testing.assert_allclose(direct,projection.fitted_target,atol=1e-8)
                np.testing.assert_allclose(scores,projection[['PLS1','PLS2']],atol=1e-8)
            checkfit=estimator().fit(x,z).predict(x).ravel()
            np.testing.assert_allclose(checkfit,direct,atol=1e-8)
            checks.append(dict(dataset=row.dataset,property=row.property,check='independent full fit, OOF, metrics and exported projections',
                               max_prediction_error=error,passed=True))
            # Verify all five ablations using a separate estimator implementation.
            dropmetrics=pd.read_csv(folder/'drop_one_metrics.csv')
            for drop in ['Phi_1','Phi_2','Ed','Eb','Epi']:
                indices=[i for i,n in enumerate(names) if n!=drop]
                pp=cross_val_predict(estimator(),x[:,indices],z,cv=splits).ravel()
                dm=dropmetrics[(dropmetrics.dataset==row.dataset)&(dropmetrics.property==row.property)&(dropmetrics.dropped_descriptor==drop)].iloc[0]
                assert np.isclose(np.sqrt(np.mean((z-pp)**2)),dm.RMSE,rtol=1e-9)
                checks.append(dict(dataset=row.dataset,property=row.property,check='independent ablation '+drop,
                                   max_prediction_error=abs(np.sqrt(np.mean((z-pp)**2))-dm.RMSE),passed=True))
    result=pd.DataFrame(checks)
    reports = Path(report_dir) if report_dir is not None else folder
    reports.mkdir(parents=True, exist_ok=True)
    result.to_csv(reports/'verification_checks.csv',index=False)
    summary=dict(passed=True,cases=18,independent_configurations=108,checks=len(checks),
                 max_error=float(result.max_prediction_error.max()))
    (reports/'verification_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def verify_robustness(root,result_folder,*,report_dir=None):
    root=Path(root);folder=Path(result_folder)
    manifest=json.loads((folder/'manifest.json').read_text())
    for path,digest in manifest['source_sha256'].items(): assert sha256(root/path)==digest
    assert manifest['dataset_sha256']==sha256(root/'03_grid_pls/grid/grid_dataset.npz')
    screen=pd.read_csv(folder/'screening.csv')
    nested=pd.read_csv(folder/'nested_selections.csv')
    equivalence=pd.read_csv(folder/'equivalence_checks.csv')
    components=pd.read_csv(folder/'component_tests.csv')
    assert screen[['dataset','property']].drop_duplicates().shape[0]==18
    assert nested.groupby(['dataset','property']).size().eq(5).all()
    assert equivalence.max_abs_prediction_error.max()<1e-8
    assert set(screen.phi)=={'raw','abs_cos'} and set(screen.energy)=={'raw','exp'}
    assert not screen.candidate_id.duplicated().all()
    for kind in ['neutral','charged','response']:
        required={'difference','ratio','log_ratio'} if kind=='response' else {'raw','log10'}
        for prop in components.property.unique():
            block=screen[(screen.dataset==kind)&(screen.property==prop)]
            assert set(block.target_scale)==required
    # Selected-scale Q2 must not pool predictions with different definitions.
    for row in pd.read_csv(folder/'nested_metrics.csv').itertuples():
        if ';' in row.target_scales_selected: assert np.isnan(row.Q2_on_common_selected_target)
    boot=pd.read_csv(folder/'selected_bootstrap.csv')
    assert boot.groupby(['dataset','property']).iteration.nunique().eq(200).all()
    summary=dict(passed=True,cases=18,transformation_candidates=len(screen),component_configurations=len(components),
                 outer_selections=len(nested),max_equivalence_error=float(equivalence.max_abs_prediction_error.max()))
    reports = Path(report_dir) if report_dir is not None else folder
    reports.mkdir(parents=True, exist_ok=True)
    (reports/'verification_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
