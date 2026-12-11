"""Single-property PLS with training-only X/Y standardization."""
from dataclasses import dataclass
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import rankdata
from .datasets import OPLS, physical_prediction

KBT = .001987204259*300
FIT_WARNINGS = []


@dataclass
class FittedPLS:
    model: object
    sx: object
    sy: object

    def predict(self, x):
        return self.sy.inverse_transform(self.model.predict(self.sx.transform(x)).reshape(-1,1)).ravel()

    def scores(self, x):
        signs = np.where(self.model.y_loadings_.ravel()<0, -1., 1.)
        return self.model.transform(self.sx.transform(x))*signs


def fit_pls(x, z, components=2):
    sx, sy = StandardScaler(), StandardScaler()
    xs, ys = sx.fit_transform(x), sy.fit_transform(np.asarray(z)[:,None])
    if not 1<=components<=min(x.shape[1], np.linalg.matrix_rank(xs)):
        raise ValueError('PLS components exceed the training feature rank.')
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        model = PLSRegression(n_components=components, scale=False, max_iter=1000, tol=1e-10).fit(xs, ys)
    FIT_WARNINGS.extend({'category':w.category.__name__, 'message':str(w.message)} for w in recorded)
    return FittedPLS(model, sx, sy)


def make_features(frame, *, phi='raw', energy='raw', t0='raw', theta='raw', drop=None):
    names = [c for c in OPLS+['t0','Theta_d'] if c in frame and c!=drop]
    values, expr, signs = [], [], []
    for name in names:
        raw = frame[name].to_numpy(float)
        mode = phi if name in ['Phi_1','Phi_2'] else energy if name in ['Ed','Eb','Epi'] else t0 if name=='t0' else theta
        if mode=='raw': v, e, s = raw, name, 1
        elif mode=='abs_cos':
            v, e = np.abs(np.cos(np.deg2rad(raw))), f'abs(cos({name}))'
            s = -1 if name=='Phi_2' else 1
        elif mode=='exp': v, e, s = np.exp(-raw/KBT), f'exp(-{name}/kBT)', -1
        else: raise ValueError((name, mode))
        values.append(v); expr.append(e); signs.append(s)
    x = np.column_stack(values)
    if not np.isfinite(x).all() or (np.std(x,axis=0)==0).any():
        raise ValueError('Nonfinite or constant descriptor.')
    return x, names, expr, signs


def describe_fit(fit, names, expressions=None, signs=None):
    m = fit.model
    ss = (m.x_scores_**2).sum(axis=0)*m.y_loadings_.ravel()**2
    w2 = m.x_weights_**2
    vip = np.sqrt(len(names)*((w2/w2.sum(axis=0))@ss)/ss.sum())
    beta = m.coef_.ravel()
    rank = rankdata(-np.abs(beta))
    out = pd.DataFrame({'descriptor':names, 'beta':beta, 'VIP':vip, 'abs_beta_rank':rank,
                        'target_coefficient_per_feature':beta*fit.sy.scale_[0]/fit.sx.scale_})
    if expressions is not None: out['feature_expression'] = expressions
    if signs is not None: out['beta_sign_in_raw_coordinate'] = np.sign(beta)*signs
    assert np.isclose((vip**2).sum(), len(names))
    return out


def performance(z, pred, frame, transform):
    physical = physical_prediction(pred, frame, transform)
    y = frame.actual_physical.to_numpy()
    finite = bool(np.isfinite(pred).all() and np.isfinite(physical).all())
    with np.errstate(over='ignore', invalid='ignore'):
        out = {'Q2':r2_score(z,pred) if np.isfinite(pred).all() else np.nan,
               'RMSE':float(np.sqrt(np.mean((z-pred)**2))), 'MAE':float(np.mean(np.abs(z-pred))),
               'physical_R2':r2_score(y,physical) if finite else np.nan,
               'physical_RMSE':float(np.sqrt(np.mean((y-physical)**2))),
               'physical_MAE':float(np.mean(np.abs(y-physical))), 'finite_predictions':finite,
               'negative_physical_fraction':float(np.mean(physical<0))}
        if 'y0' in frame:
            delta = y-frame.y0.to_numpy()
            out['delta_R2'] = r2_score(delta,physical-frame.y0.to_numpy()) if finite else np.nan
            mask = frame.y0.to_numpy()<=np.quantile(frame.y0,.01)
            out['low_neutral_target_sse_share'] = float(np.sum((z[mask]-pred[mask])**2)/max(np.sum((z-pred)**2),1e-300))
    return out


def grouped_cv(frame, x, z, transform, components=2, fold_column='fold'):
    pred = np.full(len(frame),np.nan)
    fold_rows, coefficients = [], []
    for f in sorted(frame[fold_column].unique()):
        train = np.flatnonzero(frame[fold_column].to_numpy()!=f)
        test = np.flatnonzero(frame[fold_column].to_numpy()==f)
        assert set(frame.surface_id.iloc[train]).isdisjoint(frame.surface_id.iloc[test])
        fitted = fit_pls(x[train],z[train],components)
        pred[test] = fitted.predict(x[test])
        fold_rows.append(dict(fold=int(f), n_train=len(train), n_test=len(test), **performance(z[test],pred[test],frame.iloc[test],transform)))
        coefficients.append(fitted.model.coef_.ravel())
    assert np.isfinite(pred).all()
    metric = performance(z,pred,frame,transform)
    mse = np.array([r['physical_RMSE']**2 for r in fold_rows])
    metric['physical_MSE_SE'] = float(mse.std(ddof=1)/np.sqrt(len(mse)))
    return metric, pd.DataFrame(fold_rows), pred, np.asarray(coefficients)


def export_model(fit, names, folder):
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    m = fit.model
    np.savez_compressed(folder/'model_parameters.npz', descriptor_names=np.array(names),
        x_mean=fit.sx.mean_, x_scale=fit.sx.scale_, y_mean=fit.sy.mean_, y_scale=fit.sy.scale_,
        pls_x_mean=m._x_mean, intercept=m.intercept_, beta=m.coef_.ravel(),
        rotations=m.x_rotations_, weights=m.x_weights_, y_loadings=m.y_loadings_,
        display_signs=np.where(m.y_loadings_.ravel()<0,-1.,1.))


def predict_exported(parameters, x):
    xstd = (x-parameters['x_mean'])/parameters['x_scale']-parameters['pls_x_mean']
    z = (xstd@parameters['beta']+parameters['intercept'].ravel()[0])*parameters['y_scale'][0]+parameters['y_mean'][0]
    scores = xstd@parameters['rotations']*parameters['display_signs']
    return z, scores
