import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import torch
    return (torch,)


@app.cell
def _(torch):
    A = torch.rand(100, 100)
    e, _ = torch.linalg.eig(torch.matmul(A.T, A))
    e.sqrt().sum()
    return (A,)


@app.cell
def _(A):
    U, S, V = A.svd()
    sum(S)
    return


@app.cell
def _(A):
    A.norm(p='nuc')
    return


@app.cell
def _(torch):
    def get_coherence(M):
        n, _ = M.shape
        U, S, V = M.svd()
        r = int(torch.linalg.matrix_rank(M).item())
        U = U[:, :r]
        V = V[:, :r]
    
        U_sq_norms = (U * U).sum(dim=1)
        max_norm = torch.max(U_sq_norms)
        U_norm = n/r * max_norm

        V_sq_norms = (V * V).sum(dim=1)
        max_norm = torch.max(V_sq_norms)
        V_norm = n/r * max_norm

        return max(U_norm, V_norm)
    
    
    print(get_coherence(torch.rand(100, 100)))

    u, v = torch.rand(100, 10), torch.rand(100, 10)
    M = u @ v.T
    print(get_coherence(M))

    u, v = torch.ones(100, 10)/10, torch.ones(100, 10)/10
    M = u @ v.T
    print(get_coherence(M))

    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
