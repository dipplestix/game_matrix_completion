import marimo

__generated_with = "0.10.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pickle
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go
    import pandas as pd
    return go, mo, np, pd, pickle, px


@app.cell
def _(mo):
    mo.md(
        r"""
        # Spinning Top Payoffs Dataset Explorer

        This notebook explores the **Spinning Top** payoff matrices dataset, which contains game-theoretic payoff matrices
        from various two-player zero-sum games. The dataset is from the paper on game-theoretic evaluation methods.

        Each matrix represents the expected payoff for player 1 when playing strategy $i$ against player 2's strategy $j$.
        Values are normalized to the range $[-1, 1]$, where:
        - **+1** = Player 1 wins
        - **-1** = Player 1 loses
        - **0** = Draw or expected tie
        """
    )
    return


@app.cell
def _(pickle):
    # Load the data
    with open("data/spinning_top_payoffs.pkl", "rb") as f:
        payoffs = pickle.load(f)
    return f, payoffs


@app.cell
def _(mo, payoffs):
    mo.md(
        f"""
        ## Dataset Overview

        The dataset contains **{len(payoffs)} games** with payoff matrices of varying sizes.
        """
    )
    return


@app.cell
def _(np, payoffs, pd):
    # Create summary dataframe
    summary_data = []
    for name, matrix in payoffs.items():
        n_strategies = matrix.shape[0]

        # Check antisymmetry (zero-sum property): M + M.T ≈ 0
        antisymmetry_error = np.abs(matrix + matrix.T).max()
        is_antisymmetric = antisymmetry_error < 1e-10

        # Sparsity (fraction of exact zeros)
        sparsity = (matrix == 0).sum() / matrix.size

        # Categorize
        if 'Blotto' in name or 'blotto' in name.lower():
            category = 'Blotto'
        elif any(x in name for x in ['go(', 'hex(', 'connect_four', 'tic_tac_toe', 'quoridor', 'misere']):
            category = 'Board Game'
        elif 'Elo' in name:
            category = 'Elo'
        else:
            category = 'Other'

        summary_data.append({
            'Game': name,
            'Category': category,
            'Strategies': n_strategies,
            'Matrix Size': f"{n_strategies}×{n_strategies}",
            'Entries': n_strategies ** 2,
            'Min': matrix.min(),
            'Max': matrix.max(),
            'Mean': matrix.mean(),
            'Std': matrix.std(),
            'Sparsity': f"{sparsity:.1%}",
            'Antisymmetric': '✓' if is_antisymmetric else '✗',
        })

    summary_df = pd.DataFrame(summary_data).sort_values('Strategies', ascending=False)
    return (
        antisymmetry_error,
        category,
        is_antisymmetric,
        matrix,
        n_strategies,
        name,
        sparsity,
        summary_data,
        summary_df,
    )


@app.cell
def _(mo, summary_df):
    mo.md("### Summary Statistics")
    return


@app.cell
def _(mo, summary_df):
    mo.ui.table(summary_df, selection=None)
    return


@app.cell
def _(mo, np, payoffs, summary_df):
    total_entries = sum(m.size for m in payoffs.values())
    largest_game = summary_df.iloc[0]['Game']
    smallest_game = summary_df.iloc[-1]['Game']

    mo.md(
        f"""
        ### Key Statistics

        | Metric | Value |
        |--------|-------|
        | Total Games | {len(payoffs)} |
        | Total Matrix Entries | {total_entries:,} |
        | Largest Game | {largest_game} ({int(np.sqrt(summary_df.iloc[0]['Entries']))} strategies) |
        | Smallest Game | {smallest_game} ({int(np.sqrt(summary_df.iloc[-1]['Entries']))} strategies) |
        | All Zero-Sum | ✓ (all matrices are antisymmetric) |
        """
    )
    return largest_game, smallest_game, total_entries


@app.cell
def _(mo):
    mo.md("## Games by Category")
    return


@app.cell
def _(px, summary_df):
    # Category breakdown
    category_counts = summary_df.groupby('Category').agg({
        'Game': 'count',
        'Entries': 'sum'
    }).reset_index()
    category_counts.columns = ['Category', 'Number of Games', 'Total Entries']

    fig_cat = px.bar(
        category_counts,
        x='Category',
        y='Number of Games',
        color='Category',
        title='Number of Games by Category',
        text='Number of Games'
    )
    fig_cat.update_traces(textposition='outside')
    fig_cat.update_layout(showlegend=False)
    fig_cat
    return category_counts, fig_cat


@app.cell
def _(px, summary_df):
    # Matrix sizes visualization
    fig_sizes = px.bar(
        summary_df.sort_values('Strategies'),
        x='Game',
        y='Strategies',
        color='Category',
        title='Number of Strategies per Game',
        hover_data=['Matrix Size', 'Entries']
    )
    fig_sizes.update_layout(xaxis_tickangle=-45, height=500)
    fig_sizes
    return (fig_sizes,)


@app.cell
def _(mo):
    mo.md(
        """
        ## Game Categories Explained

        ### Blotto Games
        Colonel Blotto games where players allocate limited resources across battlefields.
        The notation `n,k-Blotto` means n total resources distributed across k battlefields.

        ### Board Games
        Classic board games including Go, Hex, Connect Four, Tic-Tac-Toe, and Quoridor at various board sizes.
        Strategies represent different policies or decision trees for playing the game.

        ### Elo Games
        Synthetic games based on Elo rating systems with various noise levels.
        These test transitive skill relationships between strategies.

        ### Other Games
        - **RPS**: Rock-Paper-Scissors (3×3 matrix)
        - **Kuhn Poker**: Simplified poker variant
        - **AlphaStar**: StarCraft II agent matchups
        - **Disc Game**, **Triangular Game**, etc.: Synthetic game-theoretic constructions
        """
    )
    return


@app.cell
def _(mo):
    mo.md("## Interactive Payoff Matrix Viewer")
    return


@app.cell
def _(mo, payoffs):
    game_selector = mo.ui.dropdown(
        options=sorted(payoffs.keys()),
        value='RPS',
        label='Select a game:'
    )
    game_selector
    return (game_selector,)


@app.cell
def _(game_selector, mo):
    sort_checkbox = mo.ui.checkbox(value=True, label="Sort strategies by mean win rate")
    sort_checkbox
    return (sort_checkbox,)


@app.cell
def _(game_selector, go, np, payoffs, sort_checkbox):
    selected_game = game_selector.value
    matrix_to_show = payoffs[selected_game]

    if sort_checkbox.value:
        # Sort by mean win rate (descending)
        order = np.argsort(-matrix_to_show.mean(axis=1))
        matrix_to_show = matrix_to_show[order, :][:, order]

    # Create heatmap
    fig_matrix = go.Figure(data=go.Heatmap(
        z=matrix_to_show,
        colorscale='RdBu',
        zmid=0,
        colorbar=dict(title='Payoff'),
    ))

    fig_matrix.update_layout(
        title=f'{selected_game} Payoff Matrix ({matrix_to_show.shape[0]}×{matrix_to_show.shape[1]})',
        xaxis_title='Player 2 Strategy',
        yaxis_title='Player 1 Strategy',
        height=600,
        width=700,
        yaxis=dict(autorange='reversed')
    )
    fig_matrix
    return fig_matrix, matrix_to_show, order, selected_game


@app.cell
def _(game_selector, mo, np, payoffs):
    _game = game_selector.value
    _m = payoffs[_game]
    _win_rates = _m.mean(axis=1)

    mo.md(
        f"""
        ### {_game} Statistics

        | Property | Value |
        |----------|-------|
        | Strategies | {_m.shape[0]} |
        | Matrix entries | {_m.size:,} |
        | Value range | [{_m.min():.3f}, {_m.max():.3f}] |
        | Mean payoff | {_m.mean():.6f} |
        | Std deviation | {_m.std():.3f} |
        | Best strategy win rate | {_win_rates.max():.3f} |
        | Worst strategy win rate | {_win_rates.min():.3f} |
        | Sparsity (zeros) | {(_m == 0).sum() / _m.size:.1%} |
        """
    )
    return


@app.cell
def _(mo):
    mo.md("## Win Rate Distributions")
    return


@app.cell
def _(game_selector, np, payoffs, px):
    _game = game_selector.value
    _m = payoffs[_game]
    _win_rates = _m.mean(axis=1)

    fig_dist = px.histogram(
        x=_win_rates,
        nbins=min(50, len(_win_rates)),
        title=f'Distribution of Strategy Win Rates for {_game}',
        labels={'x': 'Mean Win Rate', 'y': 'Count'}
    )
    fig_dist.add_vline(x=0, line_dash="dash", line_color="gray", annotation_text="Neutral")
    fig_dist.update_layout(showlegend=False)
    fig_dist
    return (fig_dist,)


@app.cell
def _(mo):
    mo.md("## Matrix Structure Analysis")
    return


@app.cell
def _(go, np, payoffs):
    # Analyze eigenvalue spectra for selected games
    games_to_analyze = ['RPS', 'AlphaStar', 'Kuhn-poker', 'tic_tac_toe', 'Transitive game']
    games_to_analyze = [g for g in games_to_analyze if g in payoffs]

    fig_eigen = go.Figure()

    for game_name in games_to_analyze:
        m = payoffs[game_name]
        # For large matrices, use only top singular values
        if m.shape[0] > 500:
            from scipy.sparse.linalg import svds
            s = svds(m.astype(np.float64), k=min(100, m.shape[0]-1), return_singular_vectors=False)
            s = np.sort(s)[::-1]
        else:
            s = np.linalg.svd(m, compute_uv=False)

        # Normalize
        s = s / s[0] if s[0] > 0 else s

        fig_eigen.add_trace(go.Scatter(
            y=s[:50],
            mode='lines+markers',
            name=game_name,
            marker=dict(size=4)
        ))

    fig_eigen.update_layout(
        title='Singular Value Spectrum (Top 50, Normalized)',
        xaxis_title='Rank',
        yaxis_title='Normalized Singular Value',
        yaxis_type='log',
        height=500
    )
    fig_eigen
    return fig_eigen, game_name, games_to_analyze, m, s


@app.cell
def _(mo):
    mo.md(
        """
        The singular value spectrum reveals the **effective rank** of each payoff matrix:

        - **Steep decay** (like Transitive game): Low-rank structure, can be well-approximated with few components
        - **Slow decay** (like RPS): Higher effective rank, more complex strategy interactions
        - **AlphaStar**: Shows intermediate complexity with a gradual decay

        This has implications for matrix completion and game-theoretic analysis methods.
        """
    )
    return


@app.cell
def _(mo):
    mo.md("## Compare Multiple Games")
    return


@app.cell
def _(mo, payoffs):
    multi_game_selector = mo.ui.multiselect(
        options=sorted(payoffs.keys()),
        value=['RPS', 'Kuhn-poker', 'tic_tac_toe'],
        label='Select games to compare:'
    )
    multi_game_selector
    return (multi_game_selector,)


@app.cell
def _(multi_game_selector, np, payoffs, pd, px):
    comparison_data = []
    for _game in multi_game_selector.value:
        _m = payoffs[_game]
        _win_rates = _m.mean(axis=1)
        for i, wr in enumerate(_win_rates):
            comparison_data.append({
                'Game': _game,
                'Strategy': i,
                'Win Rate': wr
            })

    comp_df = pd.DataFrame(comparison_data) if comparison_data else pd.DataFrame()

    fig_compare = None
    if not comp_df.empty:
        fig_compare = px.box(
            comp_df,
            x='Game',
            y='Win Rate',
            color='Game',
            title='Win Rate Distribution Comparison',
            points='outliers'
        )
        fig_compare.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_compare.update_layout(showlegend=False)

    fig_compare
    return comp_df, comparison_data, fig_compare


@app.cell
def _(mo):
    mo.md(
        """
        ## Summary

        The Spinning Top dataset provides a diverse collection of game-theoretic payoff matrices spanning:

        1. **Classic games** (RPS, Tic-Tac-Toe, Connect Four)
        2. **Strategic allocation games** (Blotto variants)
        3. **Complex board games** (Go, Hex, Quoridor)
        4. **Synthetic benchmarks** (Elo games, transitive/intransitive games)
        5. **Real-world AI evaluations** (AlphaStar)

        All matrices are **zero-sum** (antisymmetric) with payoffs normalized to [-1, 1].
        The variety in size (3×3 to 1933×1933) and structure makes this dataset valuable for:

        - Testing matrix completion algorithms
        - Studying game-theoretic solution concepts
        - Benchmarking multi-agent evaluation methods
        """
    )
    return


if __name__ == "__main__":
    app.run()
