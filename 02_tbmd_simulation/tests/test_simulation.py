"""Numerical checks for TBMD and trajectory analysis."""
from pathlib import Path
import numpy as np
from tbmd.simulation import SimulationSettings, run_simulation, KernelParameters
from tbmd import _kernels
from tbmd.analysis import build_positions, analyze_trajectory, AnalysisSettings
from tbmd.relaxation import dihedral_c1
from tbmd.potentials import opls_energy
from tbmd.trajectory import save_trajectory,load_trajectory
from tbmd.datasets import load_grid
import pytest

ROOT=Path(__file__).resolve().parents[2]


def test_force_is_negative_grand_potential_gradient():
    theta=np.array([.1,.4,1.0,1.3,2.0,2.4])
    p=KernelParameters(6,-30.,0.,245000.,1.,.001,np.exp(-.001),np.array([.7,1.6,.14,-.85]),0.)
    acc,*_=_kernels.solve_a(theta,-1.,20.,300.,0,p)
    def total(q):
        _,_,omega,*_=_kernels.solve_a(q,-1.,20.,300.,0,p)
        return omega+np.sum(opls_energy(np.diff(q),p.K))
    grad=np.empty(6)
    for j in range(6):
        plus,minus=theta.copy(),theta.copy();plus[j]+=1e-6;minus[j]-=1e-6
        grad[j]=(total(plus)-total(minus))/2e-6
    np.testing.assert_allclose(acc*p.inertia,-grad,atol=3e-7,rtol=1e-6)


def test_pi_flip_preserves_electronic_grand_potential():
    theta=np.array([.1,.4,1.,1.3,2.,2.4])
    p=KernelParameters(6,-30.,0.,245000.,1.,.001,np.exp(-.001),np.array([.7,1.6,.14,-.85]),0.)
    _,_,before,*_=_kernels.solve_a(theta,-1.,20.,300.,0,p)
    theta[2]+=np.pi
    _,_,after,*_=_kernels.solve_a(theta,-1.,20.,300.,0,p)
    np.testing.assert_allclose(before,after,atol=1e-12)


def test_seeded_simulation_and_parameter_switching():
    cfg=SimulationSettings(n_units=6,production_steps=35,record_step=5,ne_steps=25,
        ne_avg_start=5,ne_avg_step=2,target_Ne=4.,initial_mode=0,mc_attempts=2,seed=7)
    a=run_simulation(cfg); b=run_simulation(cfg)
    np.testing.assert_array_equal(a['theta'],b['theta'])
    assert a['params']['production_mode']=='fixed_mu'
    assert np.isclose(a['params']['estimated_prerun_Ne'],4.,atol=1e-7)
    assert np.all(a['mu']==a['params']['production_mu'])
    assert np.isfinite(a['energy']).all() and (a['MC_accept']>0).any()
    from dataclasses import replace
    c=run_simulation(replace(cfg,t0=-10.,K=(.1,.2,.3,.4),inertia=557000.))
    assert not np.allclose(a['theta'],c['theta'])


def test_fft_acf_equals_direct_and_position_pairing():
    theta=np.random.default_rng(5).normal(size=(37,8))
    got=dihedral_c1(theta,discard_frames=3,max_lag=10,frame_interval=20.)
    phi=np.diff(theta[3:],axis=1)
    direct=np.array([np.cos(phi[:-lag] - phi[lag:]).mean() if lag else 1. for lag in range(11)])
    np.testing.assert_allclose(got['c1'],direct,atol=1e-14)
    assert got['position_c1'].shape==(4,11)
    np.testing.assert_allclose(got['position_c1'][:,0],1.,atol=1e-14)
    assert got['time'][-1]==200.
    # Unequal group sizes: central bond contributes once to the global mean.
    weights=np.array([2,2,2,1])
    np.testing.assert_allclose(np.average(got['position_c1'],axis=0,weights=weights),got['c1'],atol=1e-14)


def test_geometry_and_six_properties():
    theta=np.random.default_rng(8).uniform(0,2*np.pi,size=(80,24))
    pos=build_positions(theta,151.)
    np.testing.assert_allclose(np.linalg.norm(np.diff(pos,axis=1),axis=2),1.,atol=2e-14)
    tang=np.diff(pos,axis=1)
    dot=np.sum(-tang[:,:-1]*tang[:,1:],axis=2)
    np.testing.assert_allclose(dot,np.cos(np.deg2rad(151.)),atol=2e-14)
    out=analyze_trajectory({'theta':theta},AnalysisSettings(discard_frames=0))
    np.testing.assert_allclose(out['l'],24/(out['m']+1))
    np.testing.assert_allclose(out['Ree']**2,out['mean_Ree2'])
    np.testing.assert_allclose(out['Rg']**2,out['mean_Rg2'])


def test_trajectory_storage(tmp_path):
    data=run_simulation(SimulationSettings(n_units=6,production_steps=11,record_step=2,initial_mode=0))
    p=save_trajectory(data,tmp_path/'trajectory.npz')
    back=load_trajectory(p)
    np.testing.assert_array_equal(data['theta'],back['theta'])
    assert back['params']['seed']==data['params']['seed']


@pytest.mark.parametrize('Phi_1,Phi_2',[(155.,18.),(155.,0.),(180.,18.),(180.,0.)])
def test_descriptor_solver_matches_grid_and_stationary_minima(Phi_1,Phi_2):
    from tbmd.potentials import coefficients_from_descriptors,opls_derivative
    grid=load_grid(ROOT)['neutral']
    match=grid[(grid.Phi_1==Phi_1)&(grid.Phi_2==Phi_2)&(grid.Ed==.9)&(grid.Eb==4.)].iloc[0]
    K=coefficients_from_descriptors(Phi_1,Phi_2,.9,4.,expected_Epi=match.Epi)
    np.testing.assert_allclose(opls_energy(np.deg2rad(Phi_2),K)-opls_energy(np.deg2rad(Phi_1),K),.9,atol=1e-5)
    np.testing.assert_allclose(opls_derivative(np.deg2rad([Phi_1,Phi_2]),K),0.,atol=1e-5)
    from scipy.optimize import brentq
    angles=np.linspace(np.deg2rad(Phi_2)+1e-5,np.deg2rad(Phi_1)-1e-5,1000)
    derivative=opls_derivative(angles,K)
    barriers=[]
    for i in range(len(angles)-1):
        if derivative[i]>0 and derivative[i+1]<0:
            a=brentq(lambda x:opls_derivative(x,K),angles[i],angles[i+1])
            barriers.append(opls_energy(a,K)-opls_energy(np.deg2rad(Phi_1),K))
    assert barriers and np.isclose(max(barriers),4.,atol=1e-5)


def test_descriptor_to_md_mc_and_input_provenance():
    from tbmd.simulation import descriptor_settings
    cfg=descriptor_settings(155.,0.,.9,4.,t0=-20.,n_units=6,production_steps=31,
                            record_step=5,initial_mode=0,mc_attempts=2,seed=3)
    data=run_simulation(cfg)
    assert data['params']['descriptor_inputs']['Phi_1']==155.
    assert data['params']['descriptor_inputs']['Epi_derived']==cfg.K[0]+cfg.K[2]
    assert np.isfinite(data['energy']).all()
    from tbmd.potentials import coefficients_from_descriptors
    with pytest.raises(ValueError,match='Epi'):
        coefficients_from_descriptors(155.,0.,.9,4.,expected_Epi=100.)
