import numpy as np
from candidate.operators import divergence, gradient, laplacian

def test_shapes():
    phi = np.random.randn(4,5,6)
    gx, gy, gz = gradient(phi, 0.1, 0.1, 0.1)
    assert gx.shape == (4,5,7) and gy.shape == (4,6,6) and gz.shape == (5,5,6)

def test_div_grad_is_laplacian():
    phi = np.random.randn(8,8,8)
    assert np.allclose(divergence(gradient(phi,1,1,1),1,1,1), laplacian(phi,1,1,1), atol=1e-11)
