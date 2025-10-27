'''
Created: 2024-03-18 18:58:42
Author : Zihao Zhang
Email : zh.zhang@sjtu.edu.cn
Last Modified : 2024-03-29 16:30:52
-----
Description: 
'''

import numpy as np
import pymap3d as pm
import scipy.spatial.transform as st

def solve(X, Y):
    """
    Solve the rigid transform problem.
    X: Nx3 numpy array of source points in NED frame
    Y: Nx3 numpy array of target points in Runway frame
    Returns
    R: 3x3 rotation matrix
    t: 3x1 translation vector
    """
    # 1. Find the centroids of X and Y
    X_centroid = np.mean(X, axis=0)
    Y_centroid = np.mean(Y, axis=0)
    # 2. Subtract the centroids from X and Y
    X_prime = X - X_centroid
    Y_prime = Y - Y_centroid
    # 3. Compute the 3x3 matrix H
    H = np.dot(X_prime.T, Y_prime)
    # 4. Compute the SVD of H
    U, S, Vt = np.linalg.svd(H)
    # 5. Compute R
    R = np.dot(Vt.T, U.T)
    # 6. Special reflection case
    if np.linalg.det(R) < 0:
        print("Reflection detected")
        Vt[2] *= -1
        R = np.dot(Vt.T, U.T)
    # 7. Compute t
    t = Y_centroid - np.dot(R, X_centroid)
    return R, t

def main():
    O_LLA = np.array([-45.020125, 168.734883, 353.199476])
    O_NED = np.array([0, 0, 0])
    O_RUN = np.array([0, 0, 0])
    
    P1_LLA = np.array([-45.016275, 168.758247, 364.99922])
    P1_NED = pm.geodetic2ned(P1_LLA[0], P1_LLA[1], P1_LLA[2], O_LLA[0], O_LLA[1], O_LLA[2])
    print("P1_NED:", P1_NED)
    P1_RUN = np.array([1891, -22.5, -11.799744])
    
    P2_LLA = np.array([-45.016667, 168.758367, 364.99922])
    P2_NED = pm.geodetic2ned(P2_LLA[0], P2_LLA[1], P2_LLA[2], O_LLA[0], O_LLA[1], O_LLA[2])
    print("P2_NED:", P2_NED)
    P2_RUN = np.array([1891, 22.5, -11.799744])
    
    P3_LLA = np.array([-45.019928, 168.734823, 353.199476])
    P3_NED = pm.geodetic2ned(P3_LLA[0], P3_LLA[1], P3_LLA[2], O_LLA[0], O_LLA[1], O_LLA[2])
    print("P3_NED:", P3_NED)
    P3_RUN = np.array([0, -22.5, 0])
    
    P4_LLA = np.array([-45.020321, 168.734943, 353.199476])
    P4_NED = pm.geodetic2ned(P4_LLA[0], P4_LLA[1], P4_LLA[2], O_LLA[0], O_LLA[1], O_LLA[2])
    print("P4_NED:", P4_NED)
    P4_RUN = np.array([0, 22.5, 0])

    X = np.array([P1_NED, P2_NED, P3_NED])
    Y = np.array([P1_RUN, P2_RUN, P3_RUN])
    R, t = solve(X, Y)
    print("R:", R)
    print("t:", t)
    rot = st.Rotation.from_matrix(R)
    print("\nrot:", rot.as_euler('xyz', degrees=True))

    # Test
    P1_ESD = np.array([-247.07850646972656,54.42612075805664,-63.637855529785156])
    P1_NED = np.array([54.42612075805664,-247.07850646972656,-63.637855529785156])
    P1_RUN_ = np.dot(R, P1_NED) + t
    print("P1_RUN_:", P1_RUN_)
if __name__ == "__main__":
    main()