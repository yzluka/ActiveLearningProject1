import numpy as np

def generate_random_slice_score2D(plane_size_y=512, plane_size_x=512, patch_size=64):
    num_gaussians = np.random.randint(low=1, high=9)  # Number of Gaussian components
    
    # Create the 2D grid
    x = np.arange(0, plane_size_x)
    y = np.arange(0, plane_size_y)
    X, Y = np.meshgrid(x, y)
    
    # Initialize the mixture model
    gmm = np.zeros((plane_size_y, plane_size_x))
    
    # Randomly generate Gaussian components
    
    for _ in range(num_gaussians):
        # Random mean within the plane
        mu_y = np.random.uniform(0, plane_size_y)
        mu_x = np.random.uniform(0, plane_size_x)
        std_x, std_y = np.random.uniform(patch_size//4, patch_size, 2)
        
        # Random rotation angle for covariance
        cov_x, cov_y = std_x**2, std_y**2
        cov_xy = np.random.uniform(-0.5, 0.5) * std_x * std_y  # Random correlation
        
        # Covariance matrix
        cov_matrix = [[cov_x, cov_xy], [cov_xy, cov_y]]
        
        # Inverse and determinant for Gaussian calculation
        inv_cov = np.linalg.inv(cov_matrix)
        det_cov = np.linalg.det(cov_matrix)
        
        # Gaussian weight
        weight = np.random.uniform(0, 2)
        
        # Calculate the Gaussian density
        pos = np.dstack((X - mu_x, Y - mu_y))  # Centered positions
        exponent = -0.5 * np.einsum('...i,ij,...j', pos, inv_cov, pos)
        gaussian = weight * np.exp(exponent) / (2 * np.pi * np.sqrt(det_cov))
        
        # Add to the GMM
        gmm += gaussian
        return gmm
    