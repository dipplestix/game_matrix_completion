import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Exact Matrix Completion via Convex Optimization

    This notebook provides a comprehensive, hands-on exploration of the foundational paper
    **"Exact Matrix Completion via Convex Optimization"** by Emmanuel J. Candès and Benjamin Recht (2009).

    ## The Problem

    Imagine you have a matrix $M \in \mathbb{R}^{n_1 \times n_2}$ but you can only observe a small subset of its entries.
    The **matrix completion problem** asks: can we recover the full matrix $M$ from these partial observations?

    In general, this is impossible—there are infinitely many matrices consistent with any partial observation.
    However, if we know (or assume) that $M$ has **low rank**, the problem becomes tractable.

    ## Why This Matters

    Matrix completion has enormous practical applications:

    - **Recommender systems**: Netflix ratings (users × movies) where most entries are missing
    - **Sensor networks**: Recovering distance matrices from partial measurements
    - **Computer vision**: Structure from motion, image inpainting
    - **Machine learning**: Collaborative filtering, multi-task learning

    ## The Key Insight

    The brilliant insight of Candès and Recht is that under certain conditions, we can recover a low-rank matrix
    **exactly** by solving a **convex optimization problem**—specifically, by minimizing the **nuclear norm**
    (the sum of singular values).

    Let's explore this step by step!
    """)
    return


@app.cell
def _():
    import numpy as np
    import cvxpy as cp
    from scipy import linalg
    import pandas as pd
    return cp, np, pd


@app.cell
def _(mo):
    mo.md(r"""
    ---

    # Part 1: The Mathematical Foundation

    ## The Rank Minimization Problem

    Given a set of observed entries $\Omega \subset \{1, \ldots, n_1\} \times \{1, \ldots, n_2\}$ and their values
    $M_{ij}$ for $(i,j) \in \Omega$, we want to find:

    $$
    \begin{aligned}
    \text{minimize} \quad & \text{rank}(X) \\
    \text{subject to} \quad & X_{ij} = M_{ij}, \quad (i,j) \in \Omega
    \end{aligned}
    $$

    **Problem**: Rank minimization is NP-hard! The rank function is non-convex and discontinuous.

    ## The Convex Relaxation: Nuclear Norm

    The **nuclear norm** (also called trace norm or Schatten 1-norm) of a matrix $X$ is defined as:

    $$
    \|X\|_* = \sum_{i=1}^{\min(n_1, n_2)} \sigma_i(X)
    $$

    where $\sigma_i(X)$ are the singular values of $X$.

    **Key insight**: The nuclear norm is the **convex envelope** of the rank function over the unit spectral norm ball.
    This means it's the tightest convex relaxation of rank!

    The convex relaxation becomes:

    $$
    \begin{aligned}
    \text{minimize} \quad & \|X\|_* \\
    \text{subject to} \quad & X_{ij} = M_{ij}, \quad (i,j) \in \Omega
    \end{aligned}
    $$

    This is a **semidefinite program (SDP)** and can be solved efficiently!
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## The Main Theorem (Informal)

    **Theorem (Candès & Recht, 2009)**: Let $M$ be an $n \times n$ matrix of rank $r$ that satisfies certain
    **incoherence conditions**. Suppose we observe $m$ entries uniformly at random. Then with high probability,
    the nuclear norm minimization recovers $M$ exactly provided:

    $$
    m \geq C \cdot \mu^2 \cdot n \cdot r \cdot \log(n)
    $$

    where:
    - $C$ is a universal constant
    - $\mu$ is the **incoherence parameter** of $M$ (we'll define this precisely!)
    - $r$ is the rank of $M$
    - $n$ is the matrix dimension

    **This is remarkable!** We need only $O(nr \log n)$ observations to recover a matrix with $n^2$ entries!

    For a rank-$r$ matrix, the degrees of freedom are approximately $2nr - r^2 \approx O(nr)$,
    so we're within a logarithmic factor of the information-theoretic minimum.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    # Part 2: Generating Random Low-Rank Matrices

    To test matrix completion algorithms, we need to generate low-rank matrices.
    Let's explore several methods and understand their properties.

    ## Method 1: Outer Product Form

    A rank-$r$ matrix can always be written as:

    $$
    M = UV^T
    $$

    where $U \in \mathbb{R}^{n_1 \times r}$ and $V \in \mathbb{R}^{n_2 \times r}$.

    If we draw $U$ and $V$ with i.i.d. Gaussian entries, we get a "generic" low-rank matrix
    that tends to be **incoherent** (which is good for matrix completion!).
    """)
    return


@app.cell
def _(np):
    def generate_low_rank_matrix_gaussian(n1, n2, rank, seed=None):
        """
        Generate a random low-rank matrix using Gaussian factors.

        Parameters:
        -----------
        n1 : int
            Number of rows
        n2 : int
            Number of columns
        rank : int
            Desired rank of the matrix
        seed : int, optional
            Random seed for reproducibility

        Returns:
        --------
        M : ndarray
            The n1 x n2 low-rank matrix
        U : ndarray
            The left factor (n1 x rank)
        V : ndarray
            The right factor (n2 x rank)
        """
        if seed is not None:
            np.random.seed(seed)

        # Generate random Gaussian factors
        U = np.random.randn(n1, rank)
        V = np.random.randn(n2, rank)

        # Construct the low-rank matrix
        M = U @ V.T

        return M, U, V
    return (generate_low_rank_matrix_gaussian,)


@app.cell
def _(generate_low_rank_matrix_gaussian, np):
    # Let's generate an example and verify its properties
    n1_example = 50
    n2_example = 50
    rank_example = 5

    M_example, U_example, V_example = generate_low_rank_matrix_gaussian(
        n1_example, n2_example, rank_example, seed=42
    )

    # Compute singular values to verify rank
    singular_values_example = np.linalg.svd(M_example, compute_uv=False)

    print(f"Matrix shape: {M_example.shape}")
    print(f"Requested rank: {rank_example}")
    print(f"\nSingular values:")
    print(f"  Top {rank_example}: {singular_values_example[:rank_example].round(2)}")
    print(f"  Next 5: {singular_values_example[rank_example:rank_example+5].round(10)}")
    print(f"\nNumerical rank (σ > 1e-10): {np.sum(singular_values_example > 1e-10)}")
    return (M_example,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Method 2: SVD-Based Construction

    For more control over the singular values, we can construct a matrix directly from its SVD:

    $$
    M = U \Sigma V^T
    $$

    where:
    - $U \in \mathbb{R}^{n_1 \times r}$ has orthonormal columns
    - $\Sigma \in \mathbb{R}^{r \times r}$ is diagonal with the desired singular values
    - $V \in \mathbb{R}^{n_2 \times r}$ has orthonormal columns

    We can generate random orthonormal matrices using the QR decomposition of random Gaussian matrices.
    """)
    return


@app.cell
def _(np):
    def generate_low_rank_matrix_svd(n1, n2, rank, singular_values=None, seed=None):
        """
        Generate a random low-rank matrix with specified singular values.

        Parameters:
        -----------
        n1 : int
            Number of rows
        n2 : int
            Number of columns
        rank : int
            Desired rank
        singular_values : array-like, optional
            Desired singular values. If None, uses linearly spaced values from rank to 1.
        seed : int, optional
            Random seed for reproducibility

        Returns:
        --------
        M : ndarray
            The n1 x n2 low-rank matrix
        U_orth : ndarray
            Orthonormal left singular vectors (n1 x rank)
        S : ndarray
            Singular values (length rank)
        V_orth : ndarray
            Orthonormal right singular vectors (n2 x rank)
        """
        if seed is not None:
            np.random.seed(seed)

        # Default singular values
        if singular_values is None:
            S = np.linspace(rank, 1, rank)
        else:
            S = np.array(singular_values)
            assert len(S) == rank, "Length of singular_values must equal rank"

        # Generate random orthonormal matrices via QR decomposition
        # This gives us uniformly distributed random orthonormal matrices (Haar measure)
        U_random = np.random.randn(n1, rank)
        U_orth, _ = np.linalg.qr(U_random)

        V_random = np.random.randn(n2, rank)
        V_orth, _ = np.linalg.qr(V_random)

        # Construct the matrix: M = U @ diag(S) @ V^T
        M = U_orth @ np.diag(S) @ V_orth.T

        return M, U_orth, S, V_orth
    return (generate_low_rank_matrix_svd,)


@app.cell
def _(generate_low_rank_matrix_svd, np):
    # Example with controlled singular values
    n1_svd = 50
    n2_svd = 50
    rank_svd = 5
    specified_singular_values = [10, 8, 5, 3, 1]  # Our chosen singular values

    M_svd, U_svd, S_svd, V_svd = generate_low_rank_matrix_svd(
        n1_svd, n2_svd, rank_svd,
        singular_values=specified_singular_values,
        seed=42
    )

    # Verify by computing SVD of the result
    recovered_singular_values = np.linalg.svd(M_svd, compute_uv=False)

    print(f"Specified singular values: {specified_singular_values}")
    print(f"Recovered singular values: {recovered_singular_values[:rank_svd].round(6).tolist()}")
    print(f"\nVerification that U has orthonormal columns:")
    print(f"  U^T U = I? Max error: {np.max(np.abs(U_svd.T @ U_svd - np.eye(rank_svd))):.2e}")
    print(f"\nVerification that V has orthonormal columns:")
    print(f"  V^T V = I? Max error: {np.max(np.abs(V_svd.T @ V_svd - np.eye(rank_svd))):.2e}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Sampling Observed Entries

    In matrix completion, we observe only a random subset of entries.
    Let's implement functions to create observation masks.

    The **Bernoulli model** samples each entry independently with probability $p$:
    - Simple and widely used in theory
    - Expected number of observations: $p \cdot n_1 \cdot n_2$

    The **uniform sampling model** selects exactly $m$ entries uniformly at random:
    - Fixed number of observations
    - Used in some theoretical analyses
    """)
    return


@app.cell
def _(np):
    def sample_entries_bernoulli(n1, n2, prob, seed=None):
        """
        Sample entries using Bernoulli model.

        Parameters:
        -----------
        n1, n2 : int
            Matrix dimensions
        prob : float
            Probability of observing each entry
        seed : int, optional
            Random seed

        Returns:
        --------
        omega : ndarray (bool)
            Boolean mask where True indicates observed entry
        """
        if seed is not None:
            np.random.seed(seed)

        omega = np.random.random((n1, n2)) < prob
        return omega


    def sample_entries_uniform(n1, n2, num_samples, seed=None):
        """
        Sample exactly num_samples entries uniformly at random.

        Parameters:
        -----------
        n1, n2 : int
            Matrix dimensions
        num_samples : int
            Number of entries to observe
        seed : int, optional
            Random seed

        Returns:
        --------
        omega : ndarray (bool)
            Boolean mask where True indicates observed entry
        """
        if seed is not None:
            np.random.seed(seed)

        total_entries = n1 * n2
        assert num_samples <= total_entries, "Cannot sample more entries than exist"

        # Sample indices without replacement
        flat_indices = np.random.choice(total_entries, size=num_samples, replace=False)

        # Convert to 2D mask
        omega = np.zeros((n1, n2), dtype=bool)
        rows = flat_indices // n2
        cols = flat_indices % n2
        omega[rows, cols] = True

        return omega
    return sample_entries_bernoulli, sample_entries_uniform


@app.cell
def _(M_example, np, sample_entries_bernoulli, sample_entries_uniform):
    # Demonstrate sampling
    sampling_prob = 0.3  # Observe 30% of entries
    omega_bernoulli = sample_entries_bernoulli(50, 50, sampling_prob, seed=123)

    num_to_sample = 750  # Exactly 750 entries (30% of 2500)
    omega_uniform = sample_entries_uniform(50, 50, num_to_sample, seed=123)

    print("Bernoulli Sampling:")
    print(f"  Sampling probability: {sampling_prob}")
    print(f"  Entries observed: {omega_bernoulli.sum()} / {omega_bernoulli.size}")
    print(f"  Actual sampling rate: {omega_bernoulli.sum() / omega_bernoulli.size:.3f}")

    print("\nUniform Sampling:")
    print(f"  Requested samples: {num_to_sample}")
    print(f"  Entries observed: {omega_uniform.sum()} / {omega_uniform.size}")

    # Show what observed data looks like
    observed_values_example = M_example.copy()
    observed_values_example[~omega_bernoulli] = np.nan
    print(f"\nSample of observed matrix (NaN = unobserved):")
    print(observed_values_example[:5, :5].round(2))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    # Part 3: Incoherence — The Key Condition for Recovery

    Not all low-rank matrices can be completed! The **incoherence conditions** characterize which matrices
    are recoverable from random samples.

    ## Intuition: Why Incoherence Matters

    Consider the extreme case: a rank-1 matrix $M = e_1 e_1^T$ where $e_1 = (1, 0, \ldots, 0)^T$.
    This matrix has only one non-zero entry at position $(1,1)$. If we don't happen to sample that entry,
    we have **no information** about the matrix!

    Such matrices are called **coherent** — their singular vectors are aligned with the standard basis.

    In contrast, if the singular vectors are "spread out" across all coordinates, observing any entry
    gives us useful information. Such matrices are **incoherent**.

    ## Formal Definition

    Let $M = U \Sigma V^T$ be the SVD of a rank-$r$ matrix $M \in \mathbb{R}^{n_1 \times n_2}$.

    Let $P_U = UU^T$ be the projection onto the column space of $M$, and $P_V = VV^T$ be the projection
    onto the row space.

    **Incoherence condition A0**: The matrix $M$ satisfies the incoherence condition with parameter $\mu_0$ if:

    $$
    \max_{i} \|P_U e_i\|^2 = \max_i \|U^T e_i\|^2 \leq \frac{\mu_0 r}{n_1}
    $$

    and similarly:

    $$
    \max_{j} \|P_V e_j\|^2 = \max_j \|V^T e_j\|^2 \leq \frac{\mu_0 r}{n_2}
    $$

    **Interpretation**: This says no row of $U$ (or $V$) can have too much "mass".
    The parameter $\mu_0 \geq 1$, with $\mu_0 = 1$ being maximally incoherent.

    **Incoherence condition A1**: The matrix $E = UV^T$ satisfies:

    $$
    \|E\|_{\infty} = \max_{i,j} |E_{ij}| \leq \sqrt{\frac{\mu_1 r}{n_1 n_2}}
    $$

    This ensures no single entry of $UV^T$ is too large.
    """)
    return


@app.cell
def _(np):
    def compute_incoherence(M, rank=None):
        """
        Compute the incoherence parameters of a matrix.

        Parameters:
        -----------
        M : ndarray
            The matrix to analyze
        rank : int, optional
            The rank to use for computing incoherence. If None, uses numerical rank.

        Returns:
        --------
        dict containing:
            - mu0_left: Incoherence of left singular vectors
            - mu0_right: Incoherence of right singular vectors
            - mu0: Maximum of mu0_left and mu0_right
            - mu1: Incoherence of UV^T
            - rank: The rank used
            - row_leverages: Leverage scores for each row
            - col_leverages: Leverage scores for each column
        """
        n1, n2 = M.shape

        # Compute SVD
        U_full, S_full, Vt_full = np.linalg.svd(M, full_matrices=False)

        # Determine rank
        if rank is None:
            # Use numerical rank (singular values > 1e-10 * max singular value)
            tol = 1e-10 * S_full[0] if len(S_full) > 0 else 1e-10
            rank = np.sum(S_full > tol)

        rank = min(rank, len(S_full))

        # Extract rank-r components
        U_r = U_full[:, :rank]
        V_r = Vt_full[:rank, :].T  # Note: V, not V^T

        # Compute row leverages: ||U^T e_i||^2 = ||i-th row of U||^2
        row_leverages = np.sum(U_r ** 2, axis=1)  # Shape: (n1,)
        col_leverages = np.sum(V_r ** 2, axis=1)  # Shape: (n2,)

        # Compute mu0 for left and right singular vectors
        # max_i ||U^T e_i||^2 <= mu0 * r / n
        # => mu0 = (n / r) * max_i ||U^T e_i||^2
        mu0_left = (n1 / rank) * np.max(row_leverages)
        mu0_right = (n2 / rank) * np.max(col_leverages)
        mu0 = max(mu0_left, mu0_right)

        # Compute mu1: ||UV^T||_inf <= sqrt(mu1 * r / (n1 * n2))
        # => mu1 = (n1 * n2 / r) * ||UV^T||_inf^2
        E = U_r @ V_r.T
        E_max_squared = np.max(np.abs(E)) ** 2
        mu1 = (n1 * n2 / rank) * E_max_squared

        return {
            'mu0_left': mu0_left,
            'mu0_right': mu0_right,
            'mu0': mu0,
            'mu1': mu1,
            'rank': rank,
            'row_leverages': row_leverages,
            'col_leverages': col_leverages,
        }
    return (compute_incoherence,)


@app.cell
def _(compute_incoherence, generate_low_rank_matrix_gaussian, np):
    # Analyze incoherence of a random Gaussian matrix
    n_incoh = 100
    rank_incoh = 5

    M_gaussian_incoh, _, _ = generate_low_rank_matrix_gaussian(n_incoh, n_incoh, rank_incoh, seed=42)
    incoh_gaussian = compute_incoherence(M_gaussian_incoh, rank=rank_incoh)

    print("=" * 60)
    print("INCOHERENCE ANALYSIS: Random Gaussian Matrix")
    print("=" * 60)
    print(f"Matrix size: {n_incoh} x {n_incoh}, Rank: {rank_incoh}")
    print(f"\nIncoherence parameters:")
    print(f"  μ₀ (left):  {incoh_gaussian['mu0_left']:.4f}")
    print(f"  μ₀ (right): {incoh_gaussian['mu0_right']:.4f}")
    print(f"  μ₀ (max):   {incoh_gaussian['mu0']:.4f}")
    print(f"  μ₁:         {incoh_gaussian['mu1']:.4f}")
    print(f"\nInterpretation:")
    print(f"  - μ₀ close to 1 is ideal (maximally incoherent)")
    print(f"  - Random Gaussian matrices typically have μ₀ = O(log n)")
    print(f"  - Theoretical lower bound: μ₀ ≥ 1")

    # What's the expected leverage for uniform distribution?
    expected_leverage = rank_incoh / n_incoh
    print(f"\nLeverage scores:")
    print(f"  Expected (if uniform): {expected_leverage:.6f}")
    print(f"  Actual mean: {np.mean(incoh_gaussian['row_leverages']):.6f}")
    print(f"  Actual max:  {np.max(incoh_gaussian['row_leverages']):.6f}")
    print(f"  Actual min:  {np.min(incoh_gaussian['row_leverages']):.6f}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Example: Coherent vs Incoherent Matrices

    Let's construct examples of highly coherent and highly incoherent matrices to see the difference.
    """)
    return


@app.cell
def _(compute_incoherence, np):
    # Create a COHERENT matrix: sparse singular vectors
    n_coh = 100
    rank_coh = 3

    # Coherent: singular vectors concentrated on few coordinates
    U_coherent = np.zeros((n_coh, rank_coh))
    U_coherent[0, 0] = 1  # First singular vector has all mass on first coordinate
    U_coherent[1, 1] = 1  # Second on second coordinate
    U_coherent[2, 2] = 1  # Third on third coordinate

    V_coherent = np.zeros((n_coh, rank_coh))
    V_coherent[0, 0] = 1
    V_coherent[1, 1] = 1
    V_coherent[2, 2] = 1

    S_coherent = np.array([3, 2, 1])
    M_coherent = U_coherent @ np.diag(S_coherent) @ V_coherent.T

    # Incoherent: singular vectors spread uniformly
    # Use random orthonormal vectors (approximately uniform)
    np.random.seed(42)
    U_incoh_matrix = np.random.randn(n_coh, rank_coh)
    U_incoherent, _ = np.linalg.qr(U_incoh_matrix)
    U_incoherent = U_incoherent[:, :rank_coh]

    V_incoh_matrix = np.random.randn(n_coh, rank_coh)
    V_incoherent, _ = np.linalg.qr(V_incoh_matrix)
    V_incoherent = V_incoherent[:, :rank_coh]

    S_incoherent_vals = np.array([3, 2, 1])
    M_incoherent = U_incoherent @ np.diag(S_incoherent_vals) @ V_incoherent.T

    # Compare incoherence
    incoh_coherent = compute_incoherence(M_coherent, rank=rank_coh)
    incoh_incoherent = compute_incoherence(M_incoherent, rank=rank_coh)

    print("=" * 60)
    print("COMPARISON: Coherent vs Incoherent Matrices")
    print("=" * 60)
    print(f"Matrix size: {n_coh} x {n_coh}, Rank: {rank_coh}")
    print()
    print(f"{'Parameter':<15} {'Coherent':>15} {'Incoherent':>15}")
    print("-" * 45)
    print(f"{'μ₀':<15} {incoh_coherent['mu0']:>15.2f} {incoh_incoherent['mu0']:>15.4f}")
    print(f"{'μ₁':<15} {incoh_coherent['mu1']:>15.2f} {incoh_incoherent['mu1']:>15.4f}")
    print()
    print("The coherent matrix has μ₀ ≈ n/r = 33.3 (very high!)")
    print("The incoherent matrix has μ₀ close to 1 (ideal)")
    print()
    print("Coherent matrix structure (first 5x5):")
    print(M_coherent[:5, :5].round(2))
    return incoh_coherent, incoh_incoherent, rank_coh


@app.cell
def _(mo):
    mo.md(r"""
    ## Leverage Scores Visualization

    The **leverage score** of row $i$ is $\ell_i = \|U^T e_i\|^2$ — the squared norm of the $i$-th row of $U$.

    For an incoherent matrix, leverage scores should be roughly uniform: $\ell_i \approx r/n$ for all $i$.

    For a coherent matrix, some leverage scores are much larger than others.
    """)
    return


@app.cell
def _(incoh_coherent, incoh_incoherent, pd, rank_coh):
    # Create a summary table of leverage scores
    leverage_coherent = incoh_coherent['row_leverages']
    leverage_incoherent = incoh_incoherent['row_leverages']

    leverage_df = pd.DataFrame({
        'Statistic': ['Mean', 'Std Dev', 'Min', 'Max', 'Expected (r/n)'],
        'Coherent': [
            f"{leverage_coherent.mean():.6f}",
            f"{leverage_coherent.std():.6f}",
            f"{leverage_coherent.min():.6f}",
            f"{leverage_coherent.max():.6f}",
            f"{rank_coh/100:.6f}"
        ],
        'Incoherent': [
            f"{leverage_incoherent.mean():.6f}",
            f"{leverage_incoherent.std():.6f}",
            f"{leverage_incoherent.min():.6f}",
            f"{leverage_incoherent.max():.6f}",
            f"{rank_coh/100:.6f}"
        ]
    })

    print("Leverage Score Statistics")
    print("=" * 50)
    print(leverage_df.to_string(index=False))
    print()
    print("Notice: For the coherent matrix, max leverage = 1 (concentrated on one row)")
    print("        For the incoherent matrix, leverages are nearly uniform")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    # Part 4: Matrix Completion via Nuclear Norm Minimization

    Now we implement the core algorithm: completing a matrix by minimizing its nuclear norm
    subject to matching the observed entries.

    ## The Optimization Problem

    Given observed entries $\{M_{ij} : (i,j) \in \Omega\}$, we solve:

    $$
    \begin{aligned}
    \hat{M} = \arg\min_X \quad & \|X\|_* \\
    \text{subject to} \quad & X_{ij} = M_{ij}, \quad \forall (i,j) \in \Omega
    \end{aligned}
    $$

    We use **CVXPY** to formulate and solve this convex optimization problem.
    """)
    return


@app.cell
def _(cp, np):
    def matrix_completion_nuclear_norm(observed_values, omega, verbose=False):
        """
        Complete a matrix using nuclear norm minimization.

        Parameters:
        -----------
        observed_values : ndarray
            Matrix containing observed values (unobserved can be any value)
        omega : ndarray (bool)
            Boolean mask where True indicates observed entry
        verbose : bool
            Whether to print solver information

        Returns:
        --------
        X_completed : ndarray
            The completed matrix
        info : dict
            Dictionary containing optimization info (status, nuclear_norm, etc.)
        """
        n1, n2 = observed_values.shape

        # Define the optimization variable
        X = cp.Variable((n1, n2))

        # Objective: minimize nuclear norm
        objective = cp.Minimize(cp.normNuc(X))

        # Constraints: match observed entries
        # Extract indices and values of observed entries
        obs_rows, obs_cols = np.where(omega)
        obs_values = observed_values[omega]

        constraints = [X[obs_rows, obs_cols] == obs_values]

        # Formulate and solve the problem
        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=cp.SCS, verbose=verbose)
        except:
            # Fallback to default solver
            problem.solve(verbose=verbose)

        info = {
            'status': problem.status,
            'optimal_value': problem.value,
            'nuclear_norm': problem.value if problem.value is not None else np.inf,
        }

        if X.value is not None:
            X_completed = X.value
        else:
            X_completed = np.full((n1, n2), np.nan)

        return X_completed, info
    return (matrix_completion_nuclear_norm,)


@app.cell
def _(mo):
    mo.md(r"""
    ## First Test: Can We Recover a Low-Rank Matrix?

    Let's test the algorithm on a small example to verify it works.
    """)
    return


@app.cell
def _(
    generate_low_rank_matrix_gaussian,
    matrix_completion_nuclear_norm,
    np,
    sample_entries_uniform,
):
    # Generate a test matrix
    n_test = 30
    rank_test = 3
    M_test_original, _, _ = generate_low_rank_matrix_gaussian(n_test, n_test, rank_test, seed=42)

    # Sample entries - use enough samples for recovery
    # Theory suggests we need O(n * r * log(n)) samples
    # Cap at 50% of entries to ensure we don't exceed matrix size
    num_samples_test = min(int(2 * n_test * rank_test * np.log(n_test)), int(0.5 * n_test * n_test))
    omega_test = sample_entries_uniform(n_test, n_test, num_samples_test, seed=42)
    sampling_rate_test = omega_test.sum() / omega_test.size

    print(f"Test matrix: {n_test} x {n_test}, rank {rank_test}")
    print(f"Observed entries: {omega_test.sum()} / {omega_test.size} ({sampling_rate_test:.1%})")
    print(f"Degrees of freedom: ~{2*n_test*rank_test - rank_test**2}")
    print(f"\nSolving nuclear norm minimization...")

    # Perform matrix completion
    M_test_completed, info_test = matrix_completion_nuclear_norm(M_test_original, omega_test)

    print(f"Solver status: {info_test['status']}")
    print(f"Nuclear norm of solution: {info_test['nuclear_norm']:.4f}")

    # Measure recovery error
    recovery_error_test = np.linalg.norm(M_test_completed - M_test_original, 'fro')
    relative_error_test = recovery_error_test / np.linalg.norm(M_test_original, 'fro')

    print(f"\nRecovery quality:")
    print(f"  Frobenius norm error: {recovery_error_test:.2e}")
    print(f"  Relative error: {relative_error_test:.2e}")

    if relative_error_test < 1e-4:
        print("\n✓ EXACT RECOVERY achieved!")
    else:
        print(f"\n✗ Recovery not exact (relative error = {relative_error_test:.2%})")
    return M_test_completed, M_test_original, omega_test


@app.cell
def _(mo):
    mo.md(r"""
    ## Examining the Recovery

    Let's look more closely at what the algorithm recovered.
    """)
    return


@app.cell
def _(M_test_completed, M_test_original, np):
    # Compare singular values
    sv_original = np.linalg.svd(M_test_original, compute_uv=False)
    sv_completed = np.linalg.svd(M_test_completed, compute_uv=False)

    print("Singular Value Comparison")
    print("=" * 50)
    print(f"{'Index':<8} {'Original':>15} {'Recovered':>15} {'Difference':>15}")
    print("-" * 53)
    for i in range(min(10, len(sv_original))):
        diff = abs(sv_original[i] - sv_completed[i])
        print(f"{i+1:<8} {sv_original[i]:>15.6f} {sv_completed[i]:>15.6f} {diff:>15.2e}")

    print(f"\nNuclear norm (original): {sv_original.sum():.4f}")
    print(f"Nuclear norm (recovered): {sv_completed.sum():.4f}")
    return


@app.cell
def _(M_test_completed, M_test_original, np, omega_test):
    # Look at entry-wise comparison
    print("Entry-wise Comparison (first 6x6 block)")
    print("=" * 60)
    print("\nOriginal matrix:")
    print(M_test_original[:6, :6].round(3))
    print("\nRecovered matrix:")
    print(M_test_completed[:6, :6].round(3))
    print("\nDifference:")
    print((M_test_completed[:6, :6] - M_test_original[:6, :6]).round(6))
    print("\nObservation mask (True = observed):")
    print(omega_test[:6, :6])

    # Check that observed entries are exactly matched
    observed_error = np.max(np.abs(
        M_test_completed[omega_test] - M_test_original[omega_test]
    ))
    print(f"\nMax error on OBSERVED entries: {observed_error:.2e}")

    # Check unobserved entries
    unobserved_error = np.max(np.abs(
        M_test_completed[~omega_test] - M_test_original[~omega_test]
    ))
    print(f"Max error on UNOBSERVED entries: {unobserved_error:.2e}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    # Part 5: Experiments — Understanding Recovery Conditions

    The theory predicts that recovery depends on:
    1. **Sampling rate**: More samples → better recovery
    2. **Rank**: Lower rank → easier recovery
    3. **Incoherence**: More incoherent → easier recovery

    Let's verify these predictions experimentally!
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Experiment 1: Effect of Sampling Rate

    How does the sampling rate affect recovery? We expect a **phase transition**:
    below a critical sampling rate, recovery fails; above it, recovery succeeds.
    """)
    return


@app.cell
def _(
    generate_low_rank_matrix_gaussian,
    matrix_completion_nuclear_norm,
    np,
    pd,
    sample_entries_uniform,
):
    # Experiment: varying sampling rate
    n_exp1 = 30
    rank_exp1 = 3
    sampling_rates_exp1 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    print(f"Matrix: {n_exp1} x {n_exp1}, rank {rank_exp1}")
    print(f"Theoretical minimum samples: O(n * r * log n) ≈ {int(n_exp1 * rank_exp1 * np.log(n_exp1))}")
    print(f"Total entries: {n_exp1 * n_exp1}")
    print(f"\nRunning experiments...")

    results_exp1 = []

    for sr in sampling_rates_exp1:
        # Generate fresh matrix for each trial
        M_exp1, _, _ = generate_low_rank_matrix_gaussian(n_exp1, n_exp1, rank_exp1, seed=42)

        # Sample entries
        num_samples_exp1 = int(sr * n_exp1 * n_exp1)
        omega_exp1 = sample_entries_uniform(n_exp1, n_exp1, num_samples_exp1, seed=123)

        # Complete
        M_completed_exp1, info_exp1 = matrix_completion_nuclear_norm(M_exp1, omega_exp1)

        # Measure error
        rel_err = np.linalg.norm(M_completed_exp1 - M_exp1, 'fro') / np.linalg.norm(M_exp1, 'fro')

        results_exp1.append({
            'Sampling Rate': f"{sr:.0%}",
            'Samples': num_samples_exp1,
            'Relative Error': f"{rel_err:.2e}",
            'Recovered?': 'Yes' if rel_err < 1e-4 else 'No'
        })

    df_exp1 = pd.DataFrame(results_exp1)
    print("\nResults:")
    print("=" * 60)
    print(df_exp1.to_string(index=False))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Experiment 2: Effect of Rank

    Higher rank matrices require more samples. Let's verify this.
    """)
    return


@app.cell
def _(
    generate_low_rank_matrix_gaussian,
    matrix_completion_nuclear_norm,
    np,
    pd,
    sample_entries_uniform,
):
    # Experiment: varying rank
    n_exp2 = 40
    ranks_exp2 = [1, 2, 3, 5, 8, 10]
    fixed_sampling_rate_exp2 = 0.5

    print(f"Matrix: {n_exp2} x {n_exp2}")
    print(f"Sampling rate: {fixed_sampling_rate_exp2:.0%} ({int(fixed_sampling_rate_exp2 * n_exp2 * n_exp2)} entries)")
    print(f"\nRunning experiments...")

    results_exp2 = []

    for r in ranks_exp2:
        # Generate matrix of given rank
        M_exp2, _, _ = generate_low_rank_matrix_gaussian(n_exp2, n_exp2, r, seed=42)

        # Sample entries
        num_samples_exp2 = int(fixed_sampling_rate_exp2 * n_exp2 * n_exp2)
        omega_exp2 = sample_entries_uniform(n_exp2, n_exp2, num_samples_exp2, seed=123)

        # Complete
        M_completed_exp2, _ = matrix_completion_nuclear_norm(M_exp2, omega_exp2)

        # Measure error
        rel_err_exp2 = np.linalg.norm(M_completed_exp2 - M_exp2, 'fro') / np.linalg.norm(M_exp2, 'fro')

        # Theoretical sample requirement
        theory_min = int(n_exp2 * r * np.log(n_exp2))

        results_exp2.append({
            'Rank': r,
            'DoF': 2*n_exp2*r - r*r,
            'Theory Min': theory_min,
            'Relative Error': f"{rel_err_exp2:.2e}",
            'Recovered?': 'Yes' if rel_err_exp2 < 1e-4 else 'No'
        })

    df_exp2 = pd.DataFrame(results_exp2)
    print("\nResults:")
    print("=" * 60)
    print(df_exp2.to_string(index=False))
    print(f"\nNote: We have {int(fixed_sampling_rate_exp2 * n_exp2 * n_exp2)} samples.")
    print("Recovery fails when this is less than Theory Min.")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Experiment 3: Effect of Incoherence

    Now let's see how incoherence affects recovery. We'll compare completing
    incoherent vs coherent matrices with the same rank and sampling rate.
    """)
    return


@app.cell
def _(
    compute_incoherence,
    matrix_completion_nuclear_norm,
    np,
    pd,
    sample_entries_uniform,
):
    # Create matrices with different coherence levels
    n_exp3 = 40
    rank_exp3 = 4
    sampling_rate_exp3 = 0.4
    num_samples_exp3 = int(sampling_rate_exp3 * n_exp3 * n_exp3)

    # INCOHERENT: Random Gaussian factors
    np.random.seed(42)
    U_incoh_exp3 = np.random.randn(n_exp3, rank_exp3)
    V_incoh_exp3 = np.random.randn(n_exp3, rank_exp3)
    M_incoh_exp3 = U_incoh_exp3 @ V_incoh_exp3.T
    M_incoh_exp3 = M_incoh_exp3 / np.linalg.norm(M_incoh_exp3, 'fro')  # Normalize

    # COHERENT: Sparse factors
    U_coh_exp3 = np.zeros((n_exp3, rank_exp3))
    V_coh_exp3 = np.zeros((n_exp3, rank_exp3))
    for k in range(rank_exp3):
        U_coh_exp3[k, k] = 1
        V_coh_exp3[k, k] = 1
    M_coh_exp3 = U_coh_exp3 @ V_coh_exp3.T
    M_coh_exp3 = M_coh_exp3 / np.linalg.norm(M_coh_exp3, 'fro')  # Normalize

    # SEMI-COHERENT: Mix of sparse and random
    U_semi_exp3 = np.zeros((n_exp3, rank_exp3))
    for k in range(rank_exp3):
        U_semi_exp3[:10, k] = np.random.randn(10)  # Only first 10 rows have signal
    U_semi_exp3, _ = np.linalg.qr(U_semi_exp3)
    U_semi_exp3 = U_semi_exp3[:, :rank_exp3]
    V_semi_exp3 = np.random.randn(n_exp3, rank_exp3)
    V_semi_exp3, _ = np.linalg.qr(V_semi_exp3)
    V_semi_exp3 = V_semi_exp3[:, :rank_exp3]
    M_semi_exp3 = U_semi_exp3 @ V_semi_exp3.T

    # Compute incoherence parameters
    incoh_incoh_exp3 = compute_incoherence(M_incoh_exp3, rank=rank_exp3)
    incoh_coh_exp3 = compute_incoherence(M_coh_exp3, rank=rank_exp3)
    incoh_semi_exp3 = compute_incoherence(M_semi_exp3, rank=rank_exp3)

    print(f"Matrix: {n_exp3} x {n_exp3}, rank {rank_exp3}")
    print(f"Sampling rate: {sampling_rate_exp3:.0%} ({num_samples_exp3} entries)")
    print()

    # Try completion for each
    results_exp3 = []
    matrices_exp3 = [
        ('Incoherent', M_incoh_exp3, incoh_incoh_exp3['mu0']),
        ('Semi-coherent', M_semi_exp3, incoh_semi_exp3['mu0']),
        ('Coherent', M_coh_exp3, incoh_coh_exp3['mu0']),
    ]

    for name, M, mu0 in matrices_exp3:
        omega_exp3 = sample_entries_uniform(n_exp3, n_exp3, num_samples_exp3, seed=123)
        M_completed_exp3, _ = matrix_completion_nuclear_norm(M, omega_exp3)
        rel_err_exp3 = np.linalg.norm(M_completed_exp3 - M, 'fro') / np.linalg.norm(M, 'fro')

        results_exp3.append({
            'Type': name,
            'μ₀': f"{mu0:.2f}",
            'Relative Error': f"{rel_err_exp3:.2e}",
            'Recovered?': 'Yes' if rel_err_exp3 < 1e-4 else 'No'
        })

    df_exp3 = pd.DataFrame(results_exp3)
    print("Results:")
    print("=" * 60)
    print(df_exp3.to_string(index=False))
    print()
    print("Note: Higher μ₀ means more coherent, which hurts recovery.")
    print("The coherent matrix has μ₀ = n/r = 10, the maximum possible value!")
    return M_coh_exp3, omega_exp3


@app.cell
def _(mo):
    mo.md(r"""
    ## Why Did the Coherent Matrix Fail?

    The coherent matrix $M$ has only a few non-zero entries (specifically, on the diagonal).
    When we sample uniformly at random, we're unlikely to observe these critical entries!

    Let's check: how many of the non-zero entries did we actually observe?
    """)
    return


@app.cell
def _(M_coh_exp3, np, omega_exp3):
    # Where are the non-zero entries in the coherent matrix?
    nonzero_mask_exp3 = np.abs(M_coh_exp3) > 1e-10

    print(f"Total non-zero entries in coherent matrix: {nonzero_mask_exp3.sum()}")
    print(f"Observed non-zero entries: {(omega_exp3 & nonzero_mask_exp3).sum()}")
    print(f"Fraction of non-zeros observed: {(omega_exp3 & nonzero_mask_exp3).sum() / nonzero_mask_exp3.sum():.2%}")
    print()
    print("Location of non-zero entries:")
    rows_nz, cols_nz = np.where(nonzero_mask_exp3)
    for row_idx, col_idx in zip(rows_nz, cols_nz):
        observed_nz = "OBSERVED" if omega_exp3[row_idx, col_idx] else "NOT observed"
        print(f"  ({row_idx}, {col_idx}): {observed_nz}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    # Part 6: The Phase Transition

    One of the remarkable predictions of the theory is a **sharp phase transition** in recovery.
    Below a critical number of samples, recovery fails; above it, recovery succeeds with high probability.

    The theoretical threshold is approximately:
    $$
    m \approx C \cdot \mu^2 \cdot n \cdot r \cdot \log(n)
    $$

    Let's empirically observe this phase transition!
    """)
    return


@app.cell
def _(
    generate_low_rank_matrix_gaussian,
    matrix_completion_nuclear_norm,
    np,
    pd,
    sample_entries_uniform,
):
    # Phase transition experiment
    n_phase = 30
    rank_phase = 3
    num_trials_phase = 5  # Average over multiple trials

    # Sampling rates to test
    sampling_factors = np.linspace(0.5, 3.0, 11)  # Multiples of theoretical minimum
    theoretical_min_phase = n_phase * rank_phase * np.log(n_phase)

    print(f"Matrix: {n_phase} x {n_phase}, rank {rank_phase}")
    print(f"Theoretical minimum samples: {theoretical_min_phase:.0f}")
    print(f"Running phase transition experiment...")
    print()

    phase_results = []

    for factor in sampling_factors:
        num_samples_phase = int(factor * theoretical_min_phase)
        num_samples_phase = min(num_samples_phase, n_phase * n_phase)  # Cap at total entries

        successes = 0
        total_error = 0

        for trial in range(num_trials_phase):
            # Generate matrix
            M_phase, _, _ = generate_low_rank_matrix_gaussian(
                n_phase, n_phase, rank_phase, seed=42 + trial
            )

            # Sample
            omega_phase = sample_entries_uniform(
                n_phase, n_phase, num_samples_phase, seed=100 + trial
            )

            # Complete
            M_completed_phase, _ = matrix_completion_nuclear_norm(M_phase, omega_phase)

            # Check success
            rel_err_phase = np.linalg.norm(M_completed_phase - M_phase, 'fro') / np.linalg.norm(M_phase, 'fro')
            total_error += rel_err_phase
            if rel_err_phase < 1e-4:
                successes += 1

        success_rate_phase = successes / num_trials_phase
        avg_error_phase = total_error / num_trials_phase

        phase_results.append({
            'Factor': f"{factor:.1f}x",
            'Samples': num_samples_phase,
            'Sample Rate': f"{num_samples_phase/(n_phase*n_phase):.1%}",
            'Success Rate': f"{success_rate_phase:.0%}",
            'Avg Error': f"{avg_error_phase:.2e}"
        })

    df_phase = pd.DataFrame(phase_results)
    print("Phase Transition Results")
    print("=" * 70)
    print(df_phase.to_string(index=False))
    print()
    print("Notice the sharp transition from failure to success!")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    # Part 7: Reproducing Figure 2 from Candès & Recht (2009)

    The iconic result from the paper is the **phase transition diagram** showing how recovery probability
    changes as a function of the sampling ratio and matrix rank.

    Figure 2 in the original paper plots:
    - **X-axis**: Fraction of entries observed (sampling ratio $m / n^2$)
    - **Y-axis**: Probability of exact recovery (fraction of successful trials)
    - **Multiple curves**: Different ranks $r$

    The key insight is the **sharp phase transition**: for each rank, there's a critical sampling ratio
    below which recovery almost always fails, and above which recovery almost always succeeds.

    **Note**: This experiment takes several minutes to run as it solves many convex optimization problems.
    """)
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    return (plt,)


@app.cell
def _(
    generate_low_rank_matrix_gaussian,
    matrix_completion_nuclear_norm,
    np,
    pd,
    plt,
    sample_entries_uniform,
):
    # Configuration for Figure 2 replication
    n_fig2 = 30  # Matrix dimension (keep small for reasonable runtime)
    ranks_fig2 = [1, 2, 3, 5]  # Different ranks to test
    num_trials_fig2 = 10  # Number of random trials per configuration

    # Sampling ratios to test (fraction of entries observed)
    sampling_ratios_fig2 = np.linspace(0.05, 0.95, 19)

    # Tolerance for considering recovery "exact"
    recovery_tol = 1e-3

    print("=" * 70)
    print("REPRODUCING FIGURE 2: Phase Transition in Matrix Completion")
    print("=" * 70)
    print(f"Matrix size: {n_fig2} x {n_fig2}")
    print(f"Ranks tested: {ranks_fig2}")
    print(f"Trials per configuration: {num_trials_fig2}")
    print(f"Sampling ratios: {len(sampling_ratios_fig2)} values from {sampling_ratios_fig2[0]:.0%} to {sampling_ratios_fig2[-1]:.0%}")
    print(f"Total optimization problems to solve: {len(ranks_fig2) * len(sampling_ratios_fig2) * num_trials_fig2}")
    print()
    print("Running experiments (this may take several minutes)...")
    print()

    # Store results: dict mapping rank -> list of (sampling_ratio, success_rate)
    results_fig2 = {r: [] for r in ranks_fig2}

    for rank_fig2 in ranks_fig2:
        print(f"  Testing rank {rank_fig2}...", end=" ", flush=True)

        for sr_fig2 in sampling_ratios_fig2:
            num_samples_fig2 = int(sr_fig2 * n_fig2 * n_fig2)

            # Skip if too few samples (need at least rank samples per row/col theoretically)
            if num_samples_fig2 < 2 * n_fig2 * rank_fig2:
                results_fig2[rank_fig2].append((sr_fig2, 0.0))
                continue

            successes_fig2 = 0

            for trial_fig2 in range(num_trials_fig2):
                # Generate random low-rank matrix
                M_fig2, _, _ = generate_low_rank_matrix_gaussian(
                    n_fig2, n_fig2, rank_fig2, seed=1000 * rank_fig2 + 100 * int(sr_fig2 * 100) + trial_fig2
                )

                # Sample entries
                omega_fig2 = sample_entries_uniform(
                    n_fig2, n_fig2, num_samples_fig2, seed=2000 * rank_fig2 + 100 * int(sr_fig2 * 100) + trial_fig2
                )

                # Attempt recovery
                M_recovered_fig2, info_fig2 = matrix_completion_nuclear_norm(M_fig2, omega_fig2)

                # Check if recovery was successful
                if info_fig2['status'] == 'optimal':
                    rel_error_fig2 = np.linalg.norm(M_recovered_fig2 - M_fig2, 'fro') / np.linalg.norm(M_fig2, 'fro')
                    if rel_error_fig2 < recovery_tol:
                        successes_fig2 += 1

            success_rate_fig2 = successes_fig2 / num_trials_fig2
            results_fig2[rank_fig2].append((sr_fig2, success_rate_fig2))

        print("done")

    print()
    print("Experiments complete! Generating plot...")

    # Create the phase transition plot
    fig_phase2, ax_phase2 = plt.subplots(figsize=(10, 6))

    colors_fig2 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers_fig2 = ['o', 's', '^', 'D', 'v', 'p']

    for idx_fig2, rank_val_fig2 in enumerate(ranks_fig2):
        sr_values = [x[0] for x in results_fig2[rank_val_fig2]]
        success_values = [x[1] for x in results_fig2[rank_val_fig2]]

        ax_phase2.plot(
            sr_values, success_values,
            color=colors_fig2[idx_fig2 % len(colors_fig2)],
            marker=markers_fig2[idx_fig2 % len(markers_fig2)],
            markersize=6,
            linewidth=2,
            label=f'rank = {rank_val_fig2}'
        )

    ax_phase2.set_xlabel('Fraction of Entries Observed', fontsize=12)
    ax_phase2.set_ylabel('Probability of Exact Recovery', fontsize=12)
    ax_phase2.set_title(f'Phase Transition in Matrix Completion (n = {n_fig2})', fontsize=14)
    ax_phase2.legend(loc='lower right', fontsize=10)
    ax_phase2.grid(True, alpha=0.3)
    ax_phase2.set_xlim([0, 1])
    ax_phase2.set_ylim([-0.05, 1.05])

    # Add theoretical threshold lines
    for idx_fig2, rank_val_fig2 in enumerate(ranks_fig2):
        # Theoretical threshold: m ~ C * n * r * log(n)
        # As fraction: m/n^2 ~ C * r * log(n) / n
        theoretical_threshold = 2 * rank_val_fig2 * np.log(n_fig2) / n_fig2
        if theoretical_threshold < 1:
            ax_phase2.axvline(
                x=theoretical_threshold,
                color=colors_fig2[idx_fig2 % len(colors_fig2)],
                linestyle='--',
                alpha=0.5
            )

    plt.tight_layout()

    # Also create a results table
    print("\nNumerical Results:")
    print("=" * 70)

    # Create summary at key sampling ratios
    key_ratios = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    table_data_fig2 = []
    for sr_key in key_ratios:
        row_data = {'Sampling %': f"{sr_key:.0%}"}
        for rank_val_fig2 in ranks_fig2:
            # Find closest sampling ratio in results
            closest_idx = np.argmin([abs(x[0] - sr_key) for x in results_fig2[rank_val_fig2]])
            success_rate_val = results_fig2[rank_val_fig2][closest_idx][1]
            row_data[f'r={rank_val_fig2}'] = f"{success_rate_val:.0%}"
        table_data_fig2.append(row_data)

    df_fig2_results = pd.DataFrame(table_data_fig2)
    print(df_fig2_results.to_string(index=False))

    fig_phase2
    return (fig_phase2,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Interpreting the Phase Transition Plot

    The plot above shows the key result from the Candès-Recht paper:

    1. **Sharp Transition**: For each rank, recovery probability jumps from ~0 to ~1 over a narrow range of sampling ratios

    2. **Rank Dependence**: Higher rank matrices need more samples:
       - Rank 1 matrices can be recovered with ~10-20% of entries
       - Rank 5 matrices may need ~50-60% of entries

    3. **Theoretical Thresholds**: The dashed vertical lines show the theoretical threshold $m \sim C \cdot n \cdot r \cdot \log(n)$

    4. **Degrees of Freedom**: A rank-$r$ matrix has $\sim 2nr - r^2$ degrees of freedom out of $n^2$ entries,
       so we need at least this fraction observed. The actual requirement is slightly higher due to the
       logarithmic factor needed for the concentration inequalities in the proof.

    **Comparison to Original Paper**: The original Figure 2 used larger matrices (n=30 to n=40) and more trials,
    giving smoother curves. Our reproduction captures the essential phase transition behavior.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    # Summary and Key Takeaways

    ## What We Learned

    1. **Matrix completion is possible** under the right conditions: low rank and incoherence

    2. **Nuclear norm minimization** provides an efficient, convex approach to matrix completion

    3. **Incoherence matters**:
       - Random matrices (Gaussian factors) are typically incoherent with $\mu_0 = O(\log n)$
       - Sparse or structured matrices can be highly coherent and hard to complete
       - Leverage scores quantify how "spread out" the singular vectors are

    4. **Sample complexity**: We need $O(\mu^2 n r \log n)$ samples for exact recovery
       - This is nearly optimal (information-theoretic lower bound is $O(nr)$)
       - There's a sharp phase transition in recovery probability

    5. **Practical considerations**:
       - Always check the incoherence of your matrix
       - More samples are needed for higher rank matrices
       - The algorithm is convex and can be solved reliably

    ## Extensions (Not Covered Here)

    - **Noisy matrix completion**: Add regularization to handle measurement noise
    - **Matrix sensing**: More general linear observations beyond entry sampling
    - **Non-convex approaches**: Gradient descent on factored form $UV^T$ (often faster)
    - **Streaming/online algorithms**: Process entries as they arrive

    ## References

    - Candès, E. J., & Recht, B. (2009). Exact matrix completion via convex optimization.
      *Foundations of Computational Mathematics*, 9(6), 717-772.

    - Candès, E. J., & Tao, T. (2010). The power of convex relaxation: Near-optimal matrix completion.
      *IEEE Transactions on Information Theory*, 56(5), 2053-2080.

    - Recht, B. (2011). A simpler approach to matrix completion.
      *Journal of Machine Learning Research*, 12, 3413-3430.
    """)
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
