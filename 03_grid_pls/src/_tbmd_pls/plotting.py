"""Notebook plots; full-data fitted scatter and validation remain distinct."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from .analysis import PROPERTIES
from .datasets import KINDS
from .pls import predict_exported
from .potentials import coefficients_from_descriptors,opls_energy

LABELS = {'lambda_c':r'$\lambda_{\mathrm{c}}$', 'lambda_p':r'$\lambda_{\mathrm{p}}$',
          'l':r'$l$', 'm':r'$m$', 'Ree':r'$R_{\mathrm{ee}}$', 'Rg':r'$R_{\mathrm{g}}$'}


@dataclass
class PlotSettings:
    axes_size: tuple = (2.,2.)
    font_family: str = 'Arial'
    label_size: float = 10.
    tick_size: float = 10.
    legend_size: float = 10.
    title_size: float = 10.
    cmap: str = 'viridis'
    show_title: bool = True
    show_legend: bool = True
    show_ticks: bool = False
    show_colorbar_ticks: bool = True
    colorbar_orientation: str = 'vertical'
    colorbar_gap: float = .15
    colorbar_labelpad: float = 10.
    color_limits: tuple | None = None
    colorbar_ticks: tuple | None = None
    maximum_marker: str = '*'
    minimum_marker: str = 'X'
    smooth_fraction: float = .02
    interpolation_resolution: int = 200
    region: str = 'convex'
    alpha_radius: float = .15
    show_boundary: bool = False


def _style(settings):
    plt.rcParams.update({'font.family':settings.font_family,'font.size':settings.label_size,
                         'axes.labelsize':settings.label_size,'xtick.labelsize':settings.tick_size,
                         'ytick.labelsize':settings.tick_size,'legend.fontsize':settings.legend_size,
                         'axes.titlesize':settings.title_size})


def target_label(prop,kind,scale):
    if prop=='lambda_c':
        if kind=='response': return r'$\lambda_{\mathrm{c},+}-\lambda_{\mathrm{c},0}$'
        return r'$\lambda_{\mathrm{c},'+('0' if kind=='neutral' else '+')+r'}$'
    if prop=='lambda_p':
        if kind=='response': return r'$\log_{10}(\lambda_{\mathrm{p},+}/\lambda_{\mathrm{p},0})$'
        return r'$\log_{10}(\lambda_{\mathrm{p},'+('0' if kind=='neutral' else '+')+r'})$'
    label=LABELS[prop][1:-1]
    if scale=='log10': return '$\\log_{10}('+label+')$'
    if kind=='response': return f'{LABELS[prop]} ({scale.replace("_"," ")})'
    return LABELS[prop]


def observed_vs_fitted(root,result_folder,settings=None):
    """Two 9-panel SI figures, with OOF metrics annotated on full-fit plots."""
    settings=settings or PlotSettings(show_ticks=True)
    _style(settings)
    result_folder=Path(result_folder)
    metrics=pd.read_csv(result_folder/'validation.csv')
    figures=[]
    for block in [PROPERTIES[:3],PROPERTIES[3:]]:
        fig,axes=plt.subplots(3,3,figsize=(3*settings.axes_size[0]+1.5,3*settings.axes_size[1]+1.2),layout='constrained')
        for i,prop in enumerate(block):
            for j,kind in enumerate(KINDS):
                ax=axes[i,j]
                p=pd.read_csv(result_folder/'cases'/f'{kind}__{prop}'/'projection.csv')
                ax.scatter(p.actual_target,p.fitted_target,s=3,alpha=.35,rasterized=True)
                lo=min(p.actual_target.min(),p.fitted_target.min());hi=max(p.actual_target.max(),p.fitted_target.max())
                ax.plot([lo,hi],[lo,hi],'k--',lw=.7)
                m=metrics[(metrics.dataset==kind)&(metrics.property==prop)].iloc[0]
                ax.text(.03,.97,f'OOF Q² = {m.Q2:.3f}\nOOF RMSE = {m.RMSE:.3g}',transform=ax.transAxes,va='top',fontsize=settings.tick_size)
                ax.set_xlabel('Observed');ax.set_ylabel('Fitted')
                ax.set_title(f'{kind}: {target_label(prop,kind,m.modeling_scale)}')
        figures.append(fig)
    return figures


def coefficient_table(result_folder):
    c=pd.read_csv(Path(result_folder)/'coefficients.csv')
    table=c.pivot(index=['property','dataset'],columns='descriptor',values='beta')
    index=pd.MultiIndex.from_product([PROPERTIES,KINDS],names=['property','dataset'])
    return table.reindex(index=index,columns=['Phi_1','Phi_2','Ed','Eb','Epi','t0','Theta_d'])


def _interpolated_field(points,values,settings):
    grouped=pd.DataFrame({'x':points[:,0],'y':points[:,1],'z':values}).groupby(['x','y'],as_index=False).z.mean()
    pts=grouped[['x','y']].to_numpy(); vals=grouped.z.to_numpy()
    offset=pts.min(axis=0);span=np.maximum(np.ptp(pts,axis=0),1e-12)
    norm=(pts-offset)/span
    triang=Delaunay(norm)
    q=np.linspace(0,1,settings.interpolation_resolution)
    xx,yy=np.meshgrid(q,q); queries=np.column_stack([xx.ravel(),yy.ravel()])
    simplex=triang.find_simplex(queries)
    mask=simplex>=0
    if settings.region=='concave':
        triangles=norm[triang.simplices]
        a=np.linalg.norm(triangles[:,0]-triangles[:,1],axis=1)
        b=np.linalg.norm(triangles[:,1]-triangles[:,2],axis=1)
        c=np.linalg.norm(triangles[:,2]-triangles[:,0],axis=1)
        v,w=triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]
        area=np.abs(v[:,0]*w[:,1]-v[:,1]*w[:,0])/2
        radius=a*b*c/np.maximum(4*area,1e-15)
        retained=radius<=settings.alpha_radius
        mask &= retained[np.maximum(simplex,0)]
    elif settings.region!='convex': raise ValueError('region must be convex or concave')
    zz=LinearNDInterpolator(triang,vals)(queries).reshape(xx.shape)
    mask=mask.reshape(xx.shape)&np.isfinite(zz)
    if settings.smooth_fraction>0:
        sigma=settings.smooth_fraction*settings.interpolation_resolution
        num=gaussian_filter(np.where(mask,zz,0.),sigma=sigma)
        den=gaussian_filter(mask.astype(float),sigma=sigma)
        zz=num/np.maximum(den,1e-15)
    return xx*span[0]+offset[0],yy*span[1]+offset[1],np.where(mask,zz,np.nan),mask


def plot_distribution(root,result_folder,prop='lambda_c',kind='charged',mode='observed_scatter',settings=None):
    settings=settings or PlotSettings()
    _style(settings)
    result_folder=Path(result_folder)
    case=result_folder/'cases'/f'{kind}__{prop}'
    df=pd.read_csv(case/'projection.csv',float_precision='round_trip')
    metric=pd.read_csv(result_folder/'validation.csv').query('dataset==@kind and property==@prop').iloc[0]
    if mode not in ['observed_scatter','observed_smoothed','predicted_scatter','predicted_smoothed']:
        raise ValueError(mode)
    values=df.fitted_target.to_numpy() if mode.startswith('predicted') else df.actual_target.to_numpy()
    limits=settings.color_limits or (float(values.min()),float(values.max()))
    norm=Normalize(*limits)
    # Explicit inch placement keeps the MAIN plotting area at the requested size.
    w,h=settings.axes_size
    if settings.colorbar_orientation=='vertical':
        fig=plt.figure(figsize=(w+1.45+settings.colorbar_gap,h+1.05)); fw,fh=fig.get_size_inches()
        ax=fig.add_axes([.65/fw,.55/fh,w/fw,h/fh]); cax=fig.add_axes([(.65+w+settings.colorbar_gap)/fw,.55/fh,.12/fw,h/fh])
    elif settings.colorbar_orientation=='horizontal':
        fig=plt.figure(figsize=(w+1.05,h+1.45+settings.colorbar_gap)); fw,fh=fig.get_size_inches()
        ax=fig.add_axes([.65/fw,(.85+settings.colorbar_gap)/fh,w/fw,h/fh]); cax=fig.add_axes([.65/fw,.5/fh,w/fw,.12/fh])
    else: raise ValueError('colorbar_orientation must be vertical or horizontal')
    points=df[['PLS1','PLS2']].to_numpy()
    if mode.endswith('scatter'):
        artist=ax.scatter(*points.T,c=values,s=8,cmap=settings.cmap,norm=norm,rasterized=True)
    else:
        xx,yy,zz,mask=_interpolated_field(points,values,settings)
        artist=ax.pcolormesh(xx,yy,zz,shading='auto',cmap=settings.cmap,norm=norm,rasterized=True)
    if settings.show_boundary:
        xx,yy,_,mask=_interpolated_field(points,values,settings)
        ax.contour(xx,yy,mask.astype(float),levels=[.5],colors='k',linewidths=.6)
    refs=pd.read_csv(Path(root)/'03_grid_pls/reference/pt_family_reference.csv')
    with np.load(case/'model_parameters.npz',allow_pickle=False) as params:
        names=params['descriptor_names'].tolist()
        _,coords=predict_exported(params,refs[names].to_numpy())
    for row,xy,symbol in zip(refs.itertuples(),coords,['o','^','v','s']):
        ax.scatter(*xy,s=35,marker=symbol,facecolor='white',edgecolor='black',lw=.7,label=row.family,zorder=5)
    cmap=plt.get_cmap(settings.cmap)
    for label,index,marker in [('Maximum',int(np.argmax(df.actual_target)),settings.maximum_marker),
                               ('Minimum',int(np.argmin(df.actual_target)),settings.minimum_marker)]:
        ax.scatter(*points[index],s=90,marker=marker,facecolor=cmap(norm(values[index])),edgecolor='black',lw=.6,zorder=6)
        ax.scatter([],[],s=60,marker=marker,facecolor='white',edgecolor='black',label=label)
    ax.set_xlabel('PLS1');ax.set_ylabel('PLS2')
    if not settings.show_ticks: ax.set_xticks([]);ax.set_yticks([])
    if settings.show_title: ax.set_title(f'{kind}: {LABELS[prop]} ({mode.replace("_"," ")})')
    if settings.show_legend: ax.legend(loc='best',frameon=False)
    bar=fig.colorbar(artist,cax=cax,orientation=settings.colorbar_orientation,extend='neither')
    bar.set_label(target_label(prop,kind,metric.modeling_scale),labelpad=settings.colorbar_labelpad)
    if settings.colorbar_ticks is not None: bar.set_ticks(settings.colorbar_ticks)
    if not settings.show_colorbar_ticks: bar.set_ticks([])
    return fig


def energy_profile_for_extremum(result_folder,prop='lambda_c',kind='charged',extremum=None,settings=None):
    settings=settings or PlotSettings(show_ticks=True)
    _style(settings)
    if extremum is None: extremum='minimum' if prop=='m' else 'maximum'
    df=pd.read_csv(Path(result_folder)/'extrema.csv')
    r=df[(df.dataset==kind)&(df.property==prop)&(df.extremum==extremum)].iloc[0]
    K=coefficients_from_descriptors(r.Phi_1,r.Phi_2,r.Ed,r.Eb)
    phi=np.linspace(0,180,721);e=opls_energy(np.deg2rad(phi),K)
    fig,ax=plt.subplots(figsize=(settings.axes_size[0]+1.,settings.axes_size[1]+1.),layout='constrained')
    ax.plot(phi,e-e.min(),color='black')
    ax.set_xlabel(r'$\phi$ (degree)');ax.set_ylabel('Dihedral energy (kcal/mol)')
    if settings.show_title: ax.set_title(f'{kind}: {LABELS[prop]}, {extremum}')
    return fig,K
