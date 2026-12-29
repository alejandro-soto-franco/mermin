"""Manufactured topology, independent integer lift and periodic controls."""
import numpy as np
import pytest
from mermin.winding import (
    PlaquetteDefect, _merge, detect_defects_winding,
    diagnose_winding, dual_angle, winding_field,
)

@pytest.mark.parametrize("k", [1,2,4,6])
def test_exact_odd_phase_lattice_and_gauge(k):
    p=17
    rng=np.random.default_rng(207+k)
    for _ in range(25):
        a=rng.integers(0,p,size=(8,11))
        h=(np.roll(a,-1,axis=1)-a+p//2)%p-p//2
        v=(np.roll(a,-1,axis=0)-a+p//2)%p-p//2
        numerator=h+np.roll(v,-1,axis=1)-np.roll(h,-1,axis=0)-v
        assert np.all(numerator%p==0)
        truth=numerator//p
        theta=a*(2*np.pi/k)/p
        got=winding_field(theta,k=k,periodic=True)
        np.testing.assert_array_equal(got,truth)
        assert got.sum()==0
        gauge=theta+(2*np.pi/k)*rng.integers(-5,6,size=a.shape)+0.123
        np.testing.assert_array_equal(winding_field(gauge,k=k,periodic=True),truth)
        np.testing.assert_array_equal(winding_field(np.roll(theta,(2,3),axis=(0,1)),k=k,periodic=True),np.roll(truth,(2,3),axis=(0,1)))

def test_periodic_dual_and_detector_shift_across_seam():
    rng=np.random.default_rng(202)
    x=rng.uniform(0,np.pi,(13,17))
    assert dual_angle(x,periodic=True).shape==x.shape
    np.testing.assert_allclose(np.exp(2j*dual_angle(np.roll(x,(3,5),axis=(0,1)),periodic=True)),np.roll(np.exp(2j*dual_angle(x,periodic=True)),(3,5),axis=(0,1)),atol=1e-14)
    a=detect_defects_winding(x,periodic=True,merge_radius=0)
    b=detect_defects_winding(np.roll(x,(3,5),axis=(0,1)),periodic=True,merge_radius=0)
    expected={(int((d.position[0]+5)%17),int((d.position[1]+3)%13),d.winding) for d in a}
    assert {(int(d.position[0]),int(d.position[1]),d.winding) for d in b}==expected
    assert sum(d.winding for d in a)==0

def test_ambiguity_is_explicit():
    x=np.array([[0,np.pi/2],[0,0]])
    d=diagnose_winding(x,k=2)
    assert d.ambiguous[0,0] and d.active[0,0]
    assert not d.active[-1,:].any()
    with pytest.raises(ValueError,match='ambiguous winding'):
        winding_field(x,k=2)
    with pytest.raises(ValueError,match='vanishing order'):
        dual_angle(np.array([[0,np.pi/2],[0,np.pi/2]]))
    with pytest.raises(ValueError,match='nonfinite'):
        winding_field(np.array([[0,np.nan],[0,0]]))
    with pytest.raises(ValueError,match='positive integer'):
        winding_field(np.zeros((2,2)),k=0)

def test_periodic_merge_preserves_sign_and_centroid():
    a=PlaquetteDefect((0.,4.),.5,1)
    b=PlaquetteDefect((9.,4.),.5,1)
    c=PlaquetteDefect((0.,5.),-.5,-1)
    out=_merge([a,b,c],1.5,2,(10,10))
    assert sorted(d.winding for d in out)==[-1,2]
    positive=next(d for d in out if d.winding>0)
    assert abs(positive.position[0]-9.5)<1e-12
